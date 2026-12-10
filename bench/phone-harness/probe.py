# task: phone-harness vs iphone-agent-v2 benchmark
# step: probe the mirroring window and the home screen text
import time
t=time.time(); print("ensure_device", ensure_device(), round(time.time()-t,2))
print("screen_info", screen_info())
t=time.time(); boxes=screen(); print("screen() s", round(time.time()-t,2), "boxes", len(boxes))
print([b["text"] for b in boxes][:40])
screenshot("/tmp/ph_probe.png")
