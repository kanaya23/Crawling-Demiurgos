import urllib.request
import re

url = "https://hermes-agent.nousresearch.com/"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
html = urllib.request.urlopen(req).read().decode("utf-8", errors="ignore")

urls = set(re.findall(r'https?://[^\s"\'<>]+\.(?:png|webp|svg|jpg)', html))
for u in sorted(urls):
    print(u)
