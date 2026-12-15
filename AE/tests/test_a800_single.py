"""Single-host simulation tests. No CUDA, native compilation or SSH."""
import argparse
import ast
import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
import a800_single
import common
import controller
import e2e
import node
import report


class A800SingleTests(unittest.TestCase):
    def setUp(self):
        self.machine=common.read_json(common.ROOT/"AE/configs/a800-single.example.json")
        self.spec=common.read_json(common.ROOT/"AE/configs/e2e-a800-2p7b.json")
        self.cluster,self.config=a800_single.profiles(self.machine,self.spec,visible="GPU-a,GPU-b,GPU-c,GPU-d")

    def test_a800_profiles_select_synthetic_input_for_all_jobs(self):
        for profile in ("e2e-a800-2p7b.json", "e2e-a800-335m.json"):
            for variant in ([], ["--fig16"]):
                args = e2e.parse_args(["--platform", "a800", "--dry-run", "--config", "AE/configs/"+profile, *variant])
                cluster, config = e2e.resolve(args)
                self.assertTrue(config["smoke"])
                for c in common.cases(config):
                    if c["unsupported"]:
                        continue
                    phase = "save" if c["operation"] == "save" else "measure"
                    j = common.job(cluster, config, c, cluster["nodes"][0], "/repo", "test", 1, phase, 17600)
                    self.assertEqual(j["argv"].count("--mock-data"), 1)
                    self.assertNotIn("--data-path", j["argv"])
                    self.assertTrue(json.loads(j["env"]["AE_JOB"])["smoke"])

    def test_training_has_no_checkpoint_limiter_or_path(self):
        case = common.training_case("2p7b")
        jobs = [common.job(self.cluster,self.config,case,n,"/repo","train",1,"train",17600)
                for n in self.cluster["nodes"]]
        for j in jobs:
            self.assertIsNone(j["checkpoint"])
            self.assertNotIn("NIC_PARTITION_SESSION", j["env"])
            self.assertNotIn("LD_PRELOAD", j["env"])
            self.assertEqual(j["argv"][j["argv"].index("--train-iters")+1], "7")

    def test_external_limiter_uses_one_shared_session_for_four_agents(self):
        case=common.cases(self.config)[0]
        jobs=[common.job(self.cluster,self.config,case,n,"/repo","limit-test",1,"save",17600,"attempt") for n in self.cluster["nodes"]]
        self.assertEqual(len({j["env"]["NIC_PARTITION_SESSION"] for j in jobs}),1)
        self.assertEqual({j["env"]["NIC_PARTITION_GBPS"] for j in jobs},{"80"})
        self.assertTrue(all(j["env"]["LD_PRELOAD"].startswith("/workspace/rdma-nic-partition/") for j in jobs))
        other=common.job(self.cluster,self.config,case,self.cluster["nodes"][0],"/repo","limit-test",1,"save",17600,"different")
        self.assertNotEqual(other["env"]["NIC_PARTITION_SESSION"],jobs[0]["env"]["NIC_PARTITION_SESSION"])

    def test_2p7b_matrix_and_logical_failure_roles(self):
        common.validate(self.cluster,self.config,real=True)
        self.assertEqual(self.config["parallelism"],dict(nodes=4,gpus_per_node=1,tp=1,pp=4,dp=1))
        self.assertEqual(self.config["models"],{"2p7b":dict(layers=32,hidden_size=2560,attention_heads=32)})
        matrix=common.cases(self.config)
        self.assertEqual(len(matrix),20)
        self.assertEqual(sum(c["unsupported"] for c in matrix),1)
        c=next(c for c in matrix if c["scheme"]=="eccheck" and c["operation"]=="hw2")
        self.assertEqual(common.failed_nodes(c),[1,2])
        j=common.job(self.cluster,self.config,c,self.cluster["nodes"][0],"/repo","test",1,"measure",17600)
        self.assertEqual(json.loads(j["env"]["AE_JOB"])["failed_ranks"],[1,2])

    def test_2p7b_host_exchange_and_port_ranges(self):
        ports=set()
        for c in common.cases(self.config):
            if c["unsupported"]:continue
            phase="save" if c["operation"]=="save" else "measure"
            jobs=[common.job(self.cluster,self.config,c,n,"/repo","test",1,phase,
                             self.cluster["master_port_base"]) for n in self.cluster["nodes"]]
            masters={int(j["argv"][j["argv"].index("--master_port")+1]) for j in jobs}
            self.assertEqual(len(masters),1)
            ports.update(masters)
            for j in jobs:
                self.assertFalse({"--gemini-replicas-gdr","--concord-gdr"} & set(j["argv"]))
                self.assertIn("libnic_partition_calendar.so",j["env"]["LD_PRELOAD"])
                if c["scheme"]=="concord":
                    self.assertIn("--concord-async-parity",j["argv"])
                    self.assertEqual(j["env"]["CONCORD_REUSE_EXCHANGE_THREADS"],"1")
                    self.assertEqual(j["env"]["CONCORD_LAYER_FRONTIER_ORDER"],"layer_sid_chunk")
        self.assertEqual(len(ports),19)
        self.assertLess(max(ports)+20000+4,32768)

    def test_explicit_335m_profile_with_64_cpu_allocation(self):
        machine=copy.deepcopy(self.machine)
        machine.pop("cpu_sets_by_rank")
        small=common.read_json(common.ROOT/"AE/configs/e2e-a800-335m.json")
        cluster,config=a800_single.profiles(machine,small,cpus=list(range(64)))
        self.assertEqual([len(n["cpu_sets_by_local_rank"][0]) for n in cluster["nodes"]],[16]*4)
        self.assertEqual(config["models"]["335m"],dict(layers=24,hidden_size=1024,attention_heads=16))
        self.assertEqual(sum(not c["unsupported"] for c in common.cases(config)),19)

    def test_gpu_mask_is_preserved_and_allocation_cannot_be_exceeded(self):
        cluster,_=a800_single.profiles(self.machine,self.spec,gpus=[3,1,0,2],visible="GPU-a,GPU-b,GPU-c,GPU-d")
        self.assertEqual([n["cuda_visible_devices"] for n in cluster["nodes"]],["GPU-d","GPU-b","GPU-a","GPU-c"])
        for mask in ("", "-1", "0,1,2", "0,0,1,2"):
            with self.assertRaises(ValueError):a800_single.profiles(self.machine,self.spec,visible=mask)
        with self.assertRaisesRegex(ValueError,"64"):
            a800_single.profiles(self.machine,self.spec,cpus=list(range(24)))

    def test_shared_host_rejects_gpu_and_cpu_overlap(self):
        cluster=copy.deepcopy(self.cluster)
        cluster["nodes"][1]["gpu_ids"]=[0]
        with self.assertRaisesRegex(ValueError,"distinct GPUs"):common.validate(cluster,self.config)
        cluster=copy.deepcopy(self.cluster)
        cluster["nodes"][1]["cpu_sets_by_local_rank"]=cluster["nodes"][0]["cpu_sets_by_local_rank"]
        with self.assertRaisesRegex(ValueError,"disjoint"):common.validate(cluster,self.config)
        cluster=copy.deepcopy(self.cluster);cluster.pop("execution")
        with self.assertRaisesRegex(ValueError,"different SSH host"):common.validate(cluster,self.config)

    def test_four_agents_select_hcas_without_rank_ip_shadowing(self):
        c=common.cases(self.config)[0]
        for rank,n in enumerate(self.cluster["nodes"]):
            j=common.job(self.cluster,self.config,c,n,"/repo","test",1,"save",17600)
            argv,env=j["argv"],j["env"]
            self.assertEqual(argv[argv.index("--nnodes")+1],"4")
            self.assertEqual(argv[argv.index("--nproc_per_node")+1],"1")
            self.assertEqual(argv[argv.index("--node_rank")+1],str(rank))
            self.assertNotIn("--sequence-parallel",argv)
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"],f"GPU-{'abcd'[rank]}")
            self.assertEqual(env["RDMAV_HUGEPAGES_SAFE"],"1")
            for prefix in common.PREFIXES:
                self.assertEqual(env[prefix+"_RANKS_PER_NODE"],"1")
                self.assertEqual(env[prefix+"_LOCAL_RANK_NIC_0"],"mlx5_2" if rank<2 else "mlx5_6")
                self.assertEqual(env[prefix+"_BASE_IP"],"127.0.0.1")
                self.assertTrue(all(env[f"{prefix}_RANK_IP_{i}"]=="" for i in range(4)))
            self.assertEqual(env["ECNAIVE_RANK_IP_0"],"")

    def test_generated_flags_match_submission_parser(self):
        tree=ast.parse((common.ROOT/"megatron/training/arguments.py").read_text(encoding="utf-8"))
        flags={a.value for call in ast.walk(tree) if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute)
            and call.func.attr=="add_argument" for a in call.args if isinstance(a,ast.Constant) and isinstance(a.value,str) and a.value.startswith('--')}
        for c in common.cases(self.config):
            if c["unsupported"]:continue
            for phase in (["save"] if c["operation"]=="save" else ["prepare","measure"]):
                argv=common.job(self.cluster,self.config,c,self.cluster["nodes"][0],"/repo","test",1,phase,17600)["argv"]
                args=argv[argv.index('/repo/AE/scripts/entry.py')+1:]
                self.assertTrue({a for a in args if a.startswith('--')}<=flags)

    def test_local_rpc_never_uses_ssh(self):
        answer=subprocess.CompletedProcess([],0,b'AE_NODE_RESULT {"ok":true}\n',b'')
        with patch.object(controller.subprocess,"run",return_value=answer) as call:
            result=controller.remote(self.cluster,self.cluster["nodes"][0],dict(action="fetch",output="/tmp/test"))
        self.assertTrue(result["ok"])
        self.assertEqual(call.call_args.args[0][:2],[self.cluster["python"],"-c"])
        self.assertNotIn("ssh",call.call_args.args[0])

    def test_shared_actions_deduplicated_but_rank_actions_retained(self):
        cleanup={n["id"]:dict(action="cleanup",checkpoint="/tmp/ae/run/case/repeat") for n in self.cluster["nodes"]}
        with patch.object(controller,"remote",return_value={}) as call:
            self.assertEqual(len(controller.parallel(self.cluster,cleanup)),4)
            call.assert_called_once()
        execute={n["id"]:dict(action="execute",rank=n["id"]) for n in self.cluster["nodes"]}
        with patch.object(controller,"remote",return_value={}) as call:
            controller.parallel(self.cluster,execute)
            self.assertEqual(call.call_count,4)
        with patch.object(controller,"remote",return_value={}) as call:
            controller.acquire(self.cluster,"token","test");controller.release(self.cluster,"token")
            self.assertEqual(call.call_count,2)

    def test_local_build_compiles_once_and_checks_all_logical_nodes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            common.write_json(root/'cluster.json',self.cluster);common.write_json(root/'config.json',self.config)
            calls=[]
            def remote(cluster,n,action,stdin=None):
                calls.append(action)
                if action["action"]=="prepare":
                    self.assertEqual(len(action["nodes"]),4)
                    self.assertEqual(action["platform"],"A800")
                    return dict(environment=dict(data_files={}),modules=["concord_native"])
                return {}
            with patch.object(controller,"ROOT",root),patch.object(controller,"snapshot",return_value=(dict(digest='fixture'),b'archive')),patch.object(controller,"remote",side_effect=remote):
                manifest=controller.build(argparse.Namespace(cluster=str(root/'cluster.json'),config=str(root/'config.json'),dry_run=False))
            self.assertEqual(sum(a['action']=='prepare' for a in calls),1)
            self.assertEqual(sum(a['action']=='fetch' for a in calls),1)
            built=common.read_json(manifest)
            self.assertEqual(len(built['workers']),4)
            self.assertEqual(len(set(built['repositories'].values())),1)

    def test_ib_preflight_does_not_require_ipv4_mapped_gid(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'mlx5_2/ports/1';(p/'gids').mkdir(parents=True)
            (p/'gids/0').write_text('fe80::946d:ae03:009c:bf1c')
            (p/'link_layer').write_text('InfiniBand');(p/'state').write_text('4: ACTIVE')
            env=dict(gpu_names=['NVIDIA A800']*4,cpu_affinity=list(range(128)))
            node.validate_node(self.cluster['nodes'][0],env,'A800',True,root)
            with self.assertRaisesRegex(RuntimeError,'GID/IP mismatch'):
                node.validate_node(self.cluster['nodes'][0],env,'A800',False,root)

    def test_one_physical_lock_covers_build_run_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=argparse.Namespace(build=True,build_only=False,build_manifest=None,run_id='fixture',resume=False,keep_checkpoints=False)
            order=[]
            def acquire(cluster,token,run):order.append('lock')
            def build(args):order.append('build');return Path(tmp)/'build.json'
            def run(args):
                self.assertTrue(args.lock_token)
                order.append('run');raise RuntimeError('fixture failure')
            def release(cluster,token):order.append('unlock')
            with patch.object(e2e,'ROOT',Path(tmp)),patch.object(controller,'acquire',side_effect=acquire), \
                 patch.object(controller,'build',side_effect=build),patch.object(controller,'run',side_effect=run), \
                 patch.object(controller,'release',side_effect=release):
                with self.assertRaisesRegex(RuntimeError,'fixture failure'):e2e.execute(args,self.cluster,self.config)
            self.assertEqual(order,['lock','build','run','unlock'])

    def test_report_identifies_a800_single_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);c=dict(common.cases(self.config)[0],status='completed',repeats=[])
            for i in range(1,6):c['repeats'].append(dict(repeat=i,attempt='fixture',status='completed',validation='fixture',timing_protocol='core-pipeline-v1',metrics=dict(save_ready_s=1,iteration_with_save_s=2)))
            common.write_json(root/'manifest.json',dict(platform='A800',simulation=True,physical_nodes=1,config=self.config,cases=[c],status='completed'))
            rows=report.report(root)
            self.assertTrue(all(r['platform']=='A800' and r['simulation'] and r['physical_nodes']==1 for r in rows))
            self.assertIn('Single-host simulation',(root/'README.md').read_text())
            self.assertNotIn('Platform: **L20**',(root/'README.md').read_text())

    def test_cli_dry_run_from_outside_repository(self):
        with tempfile.TemporaryDirectory(prefix='a800 outside with spaces ') as tmp:
            command=[sys.executable,str(common.ROOT/'AE/scripts/a800_single.py'),'--run-id','outside-a800','--dry-run']
            result=subprocess.run(command,cwd=tmp,text=True,capture_output=True,encoding='utf-8',check=True)
            plan=json.loads(result.stdout)
            self.assertEqual(plan["config"]["models"],self.spec["models"])
            self.assertEqual([b["model"] for b in plan["training_baselines"]], ["2p7b"])
            self.assertEqual({c["model"] for c in plan["cases"]},{"2p7b"})
            self.assertEqual(plan["config"]["sampling"],dict(measured_repeats=5,warmup_iterations=2))
            self.assertEqual(len(plan['jobs']),4)
            self.assertEqual((plan['physical_nodes'],plan['logical_nodes']),(1,4))
            self.assertFalse(plan['ssh_executed']);self.assertFalse(plan['gpu_executed'])
            self.assertEqual(list(Path(tmp).iterdir()),[])


if __name__=='__main__':unittest.main()
