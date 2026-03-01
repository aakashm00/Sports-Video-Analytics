# download_soccernet_v3.py
from SoccerNet.Downloader import SoccerNetDownloader

SN_PATH = "data/SoccerNet"   # change to your storage location

dl = SoccerNetDownloader(LocalDirectory=SN_PATH)

# SoccerNet-v3: frames + labels (~60GB frames + ~1GB labels)
dl.downloadGames(
    files=["Labels-v3.json", "Frames-v3.zip"],
    split=["train", "valid", "test"],
    task="frames"
)