"""Offline protocol and clock tests, no model process."""
import io
import json
import unittest
from unittest.mock import Mock

from scripts import compare, concurrency as bench, staggered
from scripts.report_parallel import summarize_staggered


class StaggeredTests(unittest.TestCase):
    def test_resume_excludes_time_before_arrival_and_stalls_exclude_resume(self):
        samples = [2.0, 3.1, 6.0, 6.0, 6.2499996, 6.65]
        self.assertEqual(staggered.gap_stats(samples, 4.5)["max_gap_ms"], 2900)
        self.assertEqual(staggered.post_arrival(samples, 4.5),
                         dict(resume_ms=1500, tail_max_ms=400, tail_stalls=2))
        self.assertEqual(staggered.post_arrival(samples, 6.0),
                         dict(resume_ms=0, tail_max_ms=400, tail_stalls=2))
        self.assertEqual(staggered.post_arrival([0,1,2],1.125),
                         dict(resume_ms=875,tail_max_ms=None,tail_stalls=0))
        for times, at in (([],0),([0],0),([2,4],1),([2,4],4)):
            self.assertTrue(all(v is None for v in staggered.post_arrival(times, at).values()))

    def test_four_slot_resume_summary_preserves_missing_data_and_rejects_mixed_formats(self):
        batches = []
        for repeat, delay in enumerate([0,300,170]):
            for name in ("audio_upload","prefix0"):
                rows = [dict(slot=i,name=str(i),request=str(i),cached=0,n=11,chunks=6,after=4,
                             first_ms=54,end_ms=950,overlap=True,ok=True,max_gap_ms=500,
                             resume_ms=delay+i,tail_max_ms=200+i*30,tail_stalls=int(i==2)) for i in range(3)]
                rows.append(dict(slot=3,name=name,request=name,cached=0,n=5,first_ms=100,end_ms=450,ok=True))
                batches.append(dict(follower=name,rows=rows,repeat=repeat,ok=True,wall_ms=950))
        data = dict(ok=True,batches=batches)
        row = summarize_staggered(data,4)["prefix0"]
        self.assertEqual((row["resume_ms"],row["tail_max_ms"],row["tail_stalls"]), (172,260,3))
        self.assertEqual((row["leaders"],row["tails_with_gaps"]),(9,9))
        lead = rows[0]
        before = dict(lead)
        for change in (dict(tail_stalls=True),dict(tail_stalls=2),dict(tail_max_ms=600),
                       dict(tail_max_ms=250),dict(resume_ms=float("nan")),dict(resume_ms=600),
                       dict(resume_ms=-1),dict(after=1),dict(tail_max_ms=None)):
            lead.update(change)
            with self.assertRaises(ValueError):
                summarize_staggered(data,4)
            lead.update(before)
        lead.pop("tail_stalls")
        with self.assertRaisesRegex(ValueError,"Partial"):
            summarize_staggered(data,4)
        lead.update(before)
        rows[-1]["resume_ms"]=0
        with self.assertRaisesRegex(ValueError,"follower"):
            summarize_staggered(data,4)
        del rows[-1]["resume_ms"]
        lead.update(after=1,tail_max_ms=None)
        row = summarize_staggered(data,4)["prefix0"]
        self.assertIsNone(row["tail_max_ms"])
        self.assertEqual((row["resume_ms"],row["tail_stalls"],row["tails_with_gaps"]),(172,3,8))
        lead.update(overlap=False,after=0)
        data["ok"]=batches[-1]["ok"]=False
        with self.assertRaisesRegex(ValueError,"without overlap"):
            summarize_staggered(data,4)
        lead.update(resume_ms=None,tail_stalls=None)
        row = summarize_staggered(data,4)["prefix0"]
        self.assertTrue(all(row[k] is None for k in ("resume_ms","tail_max_ms","tail_stalls")))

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
