"""Offline protocol and clock tests, no model process."""
import io
import json
import unittest
from unittest.mock import Mock

from scripts import compare, concurrency as bench, staggered
from scripts.report_parallel import summarize_staggered


class StaggeredTests(unittest.TestCase):
    def test_intervals_count_the_gap_straddling_arrival_and_ignore_older_waits(self):
        r=staggered.gap_stats([0,1,1.01,1.52,1.54],1.5)
        self.assertEqual(r,dict(chunks=5,after=2,overlap=True,max_gap_ms=510))
        self.assertFalse(staggered.gap_stats([],0)["overlap"])
        self.assertFalse(staggered.gap_stats([1,2],0)["overlap"])
        self.assertFalse(staggered.gap_stats([1,2],2)["overlap"])
        self.assertIsNone(staggered.gap_stats([1,2],3)["max_gap_ms"])

    def test_streaming_measure_uses_unmodified_stop_rules_and_validates_cold_slot(self):
        client=Mock()
        case=bench.CASES["prefix0"]
        expected=json.loads(compare.payload_for(case))
        final=dict(stop=True,id_slot=1,stop_type="word",stopping_word="\n",
                   timings=dict(prompt_n=2000,cache_n=0,predicted_n=3,predicted_ms=75,prompt_ms=2400))
        def serve(req,timeout):
            self.assertEqual(json.loads(req.data),dict(expected,id_slot=1,cache_prompt=False))
            chunks=[dict(content=case[3][:2]),dict(content=case[3][2:]),final]
            return io.BytesIO("".join("data: "+json.dumps(c)+"\n\n" for c in chunks).encode())
        client.open.side_effect=serve
        times=[]
        row=compare.measure(client,"http://127.0.0.1:8093",case,pinned=1,on_chunk=times.append)
        self.assertEqual(len(times),2)
        self.assertTrue(row["ok"])
        self.assertEqual((row["slot"],row["stop_marker"]),(1,"newline"))
        for slot,cached in ((0,0),(1,11)):
            final["id_slot"]=slot
            final["timings"]["cache_n"]=cached
            with self.assertRaisesRegex(ValueError,"uncached"):
                compare.measure(client,"http://127.0.0.1:8093",case,pinned=1)

    def test_experiment_has_explicit_batch_flags_and_minimum_window(self):
        args=bench.parser().parse_args(["--slots","2","--out","unused","--stagger-test","--batch-size","256"])
        cmd,_=bench.params(args,8765)
        for flag in ("-b","-ub"):
            self.assertEqual(cmd[cmd.index(flag)+1],"256")
        args.slots=4
        args.context=8192
        with self.assertRaisesRegex(ValueError,"Stagger"):
            bench.params(args,8765)

    def test_wide_batch_experiment_does_not_alter_the_default_profile(self):
        for size in [768,1024,None,512,256]:
            flags=[] if size is None else ["--batch-size",str(size)]
            args=bench.parser().parse_args(["--slots","4","--out","unused",*flags])
            cmd,env=bench.params(args,8765)
            for flag in ("-b","-ub"):
                self.assertEqual(cmd[cmd.index(flag)+1],str(size or 512))
            self.assertEqual(env["CODER_V39_UB512"],"2" if (size or 512)>512 else "1")

    def test_single_slot_has_no_stream_to_overlap(self):
        args=bench.parser().parse_args(["--slots","1","--out","unused","--stagger-test"])
        with self.assertRaisesRegex(ValueError,"Stagger"):
            bench.params(args,8765)

    def test_summary_accepts_only_complete_pairs_and_marks_non_overlap(self):
        batches=[]
        for repeat,gap in enumerate([240,680,510]):
            for name in ["prefix0","audio_upload"]:
                lead=dict(slot=0,name="stream",request="a",cached=0,n=11,chunks=6,after=5,
                          first_ms=54,end_ms=950,max_gap_ms=gap,overlap=True,ok=None)
                last=dict(slot=1,name=name,request=name,cached=0,n=5,first_ms=70,end_ms=450,ok=True)
                batches.append(dict(follower=name,rows=[lead,last],repeat=repeat,ok=True,wall_ms=950))
        data=dict(ok=True,batches=batches)
        result=summarize_staggered(data,2)
        self.assertEqual([x["max_gap_ms"] for x in result.values()],[510,510])
        self.assertEqual(result["prefix0"]["overlapping"],3)
        self.assertEqual([result["prefix0"][q] for q in ("correct","checked","ungraded")],[3,3,3])
        lead["overlap"]=False
        with self.assertRaisesRegex(ValueError,"verdict"):
            summarize_staggered(data,2)
        data["ok"]=batches[-1]["ok"]=False
        result=summarize_staggered(data,2)
        self.assertIsNone(result["audio_upload"]["max_gap_ms"])
        self.assertEqual(result["audio_upload"]["overlapping"],2)
        last["request"]="other"
        with self.assertRaisesRegex(ValueError,"Changed"):
            summarize_staggered(data,2)
        batches.pop()
        with self.assertRaisesRegex(ValueError,"Missing"):
            summarize_staggered(data,2)


if __name__=="__main__":
    unittest.main()
