"""Which qai-hub-models zoo entries will not import from a pip install?

    ./venv/bin/python scripts/zoo_assets_check.py > results/zoo_assets_check.log

An entry with an external_repos folder is validated against a
release-assets.yaml that the wheel does not ship, so it fails with
"Model cannot be published: no release assets available".
"""
import os

import qai_hub_models
import yaml

root = os.path.join(os.path.dirname(qai_hub_models.__file__), "models")
models = sorted(d for d in os.listdir(root)
                if os.path.isfile(os.path.join(root, d, "manifest.yaml")))
external = [m for m in models if os.path.exists(os.path.join(root, m, "external_repos"))]
STUB = "models: []"  # the workaround this guide applies; not shipped by the wheel
broken = []
for m in external:
    assets = os.path.join(root, m, "release-assets.yaml")
    if not os.path.exists(assets) or open(assets).read().strip() == STUB:
        broken.append(m)
from importlib.metadata import version
print(f"# qai-hub-models {version('qai-hub-models')}")
print(f"{len(models)} zoo models, {len(external)} with external_repos, "
      f"{len(broken)} of them without a shipped release-assets.yaml")
print(" ".join(broken))
