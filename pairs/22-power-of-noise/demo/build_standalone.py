# Rebuild demo_standalone.html from demo.html and demo_data.js, without touching the data.
# (build_demo_data.py does the same after rebuilding the data from the frozen run.)
import os

HERE = os.path.dirname(os.path.abspath(__file__))
html = open(os.path.join(HERE, "demo.html"), encoding="utf-8").read()
data = open(os.path.join(HERE, "demo_data.js"), encoding="utf-8").read().rstrip("\n")
tag = '<script src="demo_data.js"></script>'
assert html.count(tag) == 1 and data.startswith("window.DEMO = ") and data.endswith(";")
alone = html.replace(tag, "<script>" + data.replace("</", "<\\/") + "</script>")
assert "url(" not in alone and "http" not in alone.split("<script>")[0]      # nothing left to fetch
with open(os.path.join(HERE, "demo_standalone.html"), "w", encoding="utf-8") as f:
    f.write(alone)
print(f"wrote demo_standalone.html: {os.path.getsize(os.path.join(HERE, 'demo_standalone.html')) / 1e6:.1f} MB")
