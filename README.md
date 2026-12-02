# SceneUpdate-Detect-Then-Refine

[video](https://img.youtube.com/vi/_sPOA7S9RrY/0.jpg)

[![](https://img.youtube.com/vi/_sPOA7S9RrY/0.jpg)](https://youtu.be/_sPOA7S9RrY)

### paper

* [arXiv](https://arxiv.org/abs/2612.00927)

### Installation

```bash
# this repo
git clone https://github.com/ChadLin9596/SceneUpdate-Detect-Then-Refine

# dependent repo
git clone https://github.com/ChadLin9596/python_utils
git clone https://github.com/ChadLin9596/ScenePoint-ETK
git clone https://github.com/ChadLin9596/SceneEdited-Dataset
git clone https://github.com/ChadLin9596/SceneEdited-VGGT-baseline --recursive
git clone https://github.com/ChadLin9596/SceneEdited-MASt3R-baseline --recursive
git clone https://github.com/ChadLin9596/SceneEdited-DUSt3R-baseline --recursive

# path setting
# modify ScenePoint-ETK/src/scene_point_etk/config.json
# modify SceneEdited-Dataset/config.json

# create a Python 3.9-3.12 virtual environment
$ source <directory of virtual environment>/bin/activate
(env)$ pip install -e ./ScenePoint-ETK
(env)$ pip install -e ./SceneEdited-Dataset
(env)$ pip install -e ./SceneEdited-VGGT-baseline
(env)$ pip install -e ./SceneEdited-MASt3R-baseline
(env)$ pip install -e ./SceneEdited-DUSt3R-baseline
```

### TODO

* [ ] complete installation instruction
* [ ] automate installation via pyproject.toml (pip install this repo)
* [ ] release SceneEdited2 dataset
* [ ] complete project webpage

### Citation

```
@misc{DetectThenRefine
    author        = {Lin, Chad and Chin, Tat-Jun and Garg, Sourav and Dayoub, Feras},
    title         = {Detect Then Refine: Image-Derived Geometry for LiDAR Map Updating},
    year          = {2026},
    eprint        = {2612:00927},
    archivePrefix = {arXiv},
    primaryClass  = {cd.CV},
    url           = {https://arxiv.org/abs/2612.00927}
}
```

