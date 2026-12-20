"""HTTP and input checks using synthetic images; no fabricated FER scores."""
import io
import unittest
from PIL import Image
from fastapi.testclient import TestClient
from webdemo.app import create_app
from webdemo.service import decode_image,crop_input,choose_models,DemoError,MAX_BYTES

def fixture_image(size=(64,64),fmt="PNG"):
    f=io.BytesIO();Image.new("RGB",size,(52,80,100)).save(f,format=fmt)
    return f.getvalue()

class FixtureService:
    def catalog(self):return {"status":"fixture","models":[]}
    def analyze(self,payload,mode,mid,crop,gradcam,target):
        im=decode_image(payload)
        return {"fixture":True,"size":list(im.size),"models":list(choose_models(mode,mid)),"gradcam":gradcam,"target":target}

class Phase8Tests(unittest.TestCase):
    def setUp(self):self.client=TestClient(create_app(FixtureService()))
    def test_decode(self):
        self.assertEqual(decode_image(fixture_image()).size,(64,64))
        for payload in (b"",b"not an image",fixture_image((10,10)),fixture_image(fmt="GIF")):
            with self.assertRaises(DemoError):decode_image(payload)
    def test_aligned_crop(self):
        im=decode_image(fixture_image())
        out,meta=crop_input(im,"aligned")
        self.assertEqual(out.size,im.size);self.assertIsNone(meta["face_count"])
    def test_modes(self):
        self.assertEqual(choose_models("pair","M06"),("M05","M06"))
        self.assertEqual(len(choose_models("all","M01")),6)
        with self.assertRaises(DemoError):choose_models("single","M99")
    def test_home_status_assets(self):
        self.assertEqual(self.client.get("/").status_code,200)
        self.assertIn("FER Lab",self.client.get("/").text)
        self.assertEqual(self.client.get("/static/app.js").status_code,200)
        self.assertEqual(self.client.get("/api/status").json()["status"],"fixture")
    def test_analyze_form(self):
        response=self.client.post("/api/analyze",files={"image":("test.png",fixture_image(),"image/png")},
             data={"mode":"pair","model":"M04","crop_mode":"aligned","gradcam":"true","target":"2"})
        self.assertEqual(response.status_code,200,response.text)
        self.assertEqual(response.json()["models"],["M03","M04"])
        self.assertEqual(response.json()["target"],2)
    def test_reject_errors(self):
        files={"image":("test.png",fixture_image(),"image/png")}
        self.assertEqual(self.client.post("/api/analyze",files=files,data={"model":"X"}).status_code,400)
        self.assertEqual(self.client.post("/api/analyze",files=files,data={"target":"7"}).status_code,400)
        self.assertEqual(self.client.post("/api/analyze",files=files,headers={"Origin":"https://untrusted.example"}).status_code,403)
        self.assertEqual(self.client.post("/api/analyze",files={"image":("bad.png",b"bad","image/png")}).status_code,415)
        self.assertEqual(self.client.post("/api/analyze",files={"image":("big.png",b"x"*(MAX_BYTES+1),"image/png")}).status_code,413)

if __name__=="__main__":unittest.main()
