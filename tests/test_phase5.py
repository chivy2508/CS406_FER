import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
import zipfile
import numpy as np
from evaluation.metrics import classification_metrics
from evaluation.guard import validate_metadata,load_reference,LABELS
from evaluation.report import plot_and_tables
from tools.package_test_inputs import unique_member
from training.protocol import digest


class Phase5Tests(unittest.TestCase):
    def test_reference_and_selection(self):
        ref=load_reference()
        self.assertEqual(len(ref["runs"]),6)
        self.assertEqual(ref["pipeline"],"P01")
        from evaluation.guard import HERE
        s=json.loads((HERE/"pilot_selection.json").read_text())
        self.assertEqual(s["selection_sha256"],ref["selection_sha256"])
        self.assertEqual(s["selection_sha256"],digest({k:v for k,v in s.items() if k!="selection_sha256"}))

    def test_metrics_and_zero_support(self):
        a=np.array([0,0,1,1,2,6]);b=np.array([0,1,1,1,2,0])
        m=classification_metrics(a,b)
        self.assertEqual(m["n"],6)
        self.assertAlmostEqual(m["accuracy"],4/6)
        self.assertAlmostEqual(m["per_class"][0]["f1"],.5)
        self.assertEqual(m["per_class"][3]["f1"],0)
        self.assertEqual(m["confusion_matrix"][6][0],1)
        with self.assertRaises(ValueError):classification_metrics([7],[0])
        with self.assertRaises(ValueError):classification_metrics([],[])

    def fixture(self):
        spec={"model":"M01","profile":"main","seed":42,"pipeline":"P01","selection_sha256":"a","manifest_sha256":"b",
              "experiment_fingerprint":"c","label_order":list(LABELS),"pretrained":True}
        history=b"epoch,val_macro_f1,val_accuracy\n1,0.5,0.6\n2,0.4,0.5\n"
        s={"status":"complete","spec":spec,"spec_sha256":digest(spec),"best_checkpoint":"best.pt",
           "best_checkpoint_sha256":"z","epochs_completed":2,"best_validation":{"epoch":1,"macro_f1":.5,"accuracy":.6,"n":1227}}
        ref={"seed":42,"pipeline":"P01","selection_sha256":"a","manifest_sha256":"b","experiment_fingerprint":"c","runs":{"M01":{
            "summary_digest":digest(s),"history_sha256":hashlib.sha256(history).hexdigest(),"spec_sha256":digest(spec),"best_checkpoint_sha256":"z"}}}
        return s,spec,history,ref

    def test_metadata_rejects_wrong_model_and_tampering(self):
        s,sp,h,ref=self.fixture()
        self.assertEqual(validate_metadata("M01",s,sp,h,ref),s)
        with self.assertRaises(ValueError):validate_metadata("M01",s,{**sp,"model":"M02"},h,ref)
        with self.assertRaises(ValueError):validate_metadata("M01",s,sp,h+b"\n",ref)
        with self.assertRaises(ValueError):validate_metadata("M01",{**s,"status":"paused"},sp,h,ref)

    def test_unique_zip_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"a.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("M01_s42/best.pt",b"fixture")
            with zipfile.ZipFile(p) as z:
                self.assertEqual(unique_member(z,"best.pt"),"M01_s42/best.pt")
                with self.assertRaises(ValueError):unique_member(z,"summary.json")

    def test_report_fixture(self):
        # Synthetic fixture only: exercises table and figure generation, not RAF-DB inference.
        q=np.arange(7);r=classification_metrics(q,q)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows={}
            for i in range(1,7):
                mid=f"M{i:02}";(root/mid).mkdir()
                rows[mid]={"architecture":"fixture","cbam":i%2==0,"parameters":i,
                           "validation":{**r,"epoch":1},"test":r,"checkpoint_sha256":"fixture","evaluation_seconds":1.0}
            plot_and_tables(root,rows)
            self.assertTrue((root/"test_summary.csv").is_file())
            self.assertTrue((root/"test_cbam_delta.svg").is_file())
            self.assertTrue((root/"M06/confusion_matrix.png").is_file())

if __name__=="__main__":unittest.main()
