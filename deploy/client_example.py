"""Call the AutoBG reflections API (what the pipeline does per car).
   python deploy/client_example.py http://localhost:8100 car.png car_shadow.png B out.jpg
"""
import sys, time, requests

url, car, shadow, option, out = sys.argv[1:6]
files = {"car": open(car, "rb")}
if shadow != "-":
    files["shadow"] = open(shadow, "rb")
t = time.time()
r = requests.post(f"{url}/v1/reflect", files=files,
                  data={"option": option, "format": "jpg", "quality": "95"},   # optional: "backdrop_id": "floor_satin_light"
                  headers={"X-API-Key": ""}, timeout=180)                       # set the key if AUTOBG_API_KEY is set
r.raise_for_status()
open(out, "wb").write(r.content)
print(f"{out}: option {r.headers['X-AutoBG-Option']}, view {r.headers['X-AutoBG-View']}, "
      f"tyres {r.headers['X-AutoBG-Tyres']}, server {r.headers['X-Process-Ms']} ms, round trip {time.time() - t:.2f} s")
