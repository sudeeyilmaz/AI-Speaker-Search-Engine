from speechbrain.inference.speaker import SpeakerRecognition
from config import device

model = SpeakerRecognition.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="tmp_model",
    run_opts={"device": str(device)}
)
