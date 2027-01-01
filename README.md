<h1 align="center">Which bin does it go in?</h1>

<p align="center">
  Take a photo of a piece of waste. A fine-tuned EfficientNet-B6 picks one of ten bins and shows how sure it is.<br>
  <a href="https://which-bin-does-it-go-in.vercel.app"><b>Try it live</b></a>
</p>

<a href="https://which-bin-does-it-go-in.vercel.app"><img src="assets/website.jpg" alt="The website: a photo of pink shoes has opened the purple shoes bin, and the other nine bins are squeezed to the sides"></a>

The ten bins are the chart. After a photo is checked, each bin takes up as much width as the model's confidence in it, so a sure answer opens one bin wide and an unsure one leaves several half open.

## Results

The model is right on **94.29%** of 1,839 test photos it never saw in training.

![One bar for each kind of waste, coloured by the bins its test photos went into](assets/results.png)

Each row is one kind of waste. The colours show which bins its photos went into, so a row in one solid colour means no mistakes.

- **Best:** clothes (99%), shoes (97%), battery and biological (96%).
- **Weakest:** trash (79%). It has the fewest photos and no single look.
- **Most common mix-ups:** glass taken for metal (11 photos), plastic for glass (8) and plastic for metal (7).

<details>
<summary>Precision, recall and F1 for each class</summary>

| Class | Precision | Recall | F1 | Test photos |
|---|---:|---:|---:|---:|
| battery | 0.956 | 0.965 | 0.960 | 113 |
| biological | 0.962 | 0.962 | 0.962 | 105 |
| cardboard | 0.948 | 0.953 | 0.950 | 211 |
| clothes | 0.986 | 0.989 | 0.988 | 284 |
| glass | 0.942 | 0.931 | 0.936 | 261 |
| metal | 0.820 | 0.943 | 0.877 | 140 |
| paper | 0.935 | 0.940 | 0.938 | 200 |
| plastic | 0.943 | 0.892 | 0.917 | 240 |
| shoes | 0.977 | 0.972 | 0.975 | 217 |
| trash | 0.900 | 0.794 | 0.844 | 68 |

</details>

## How it works

```mermaid
flowchart LR
  A[Photo] --> B[Shrunk in<br>the browser]
  B --> C[Python function<br>on Vercel]
  C --> D[EfficientNet-B6<br>in ONNX Runtime]
  D --> E[Ten scores,<br>ten bins]
```

The photo is checked once and not saved.

**Data.** 12,259 photos in ten classes from [Garbage Classification V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2), split 70 / 15 / 15 into training, validation and test. The split is stratified, because there are four times as many photos of clothes as of trash.

**Training.** The model starts from ImageNet weights and gets a new ten-way last layer. It trains for three epochs at a learning rate of 1e-3, then two at 1e-4. Photos are resized to 224 × 224, and training photos are also flipped, rotated and changed in brightness and contrast.

| Epoch | Learning rate | Training accuracy | Validation accuracy |
|---:|---:|---:|---:|
| 1 | 1e-3 | 71.29% | 79.55% |
| 2 | 1e-3 | 81.07% | 86.84% |
| 3 | 1e-3 | 84.49% | 81.57% |
| 4 | 1e-4 | 91.80% | 93.04% |
| 5 | 1e-4 | 94.73% | 93.75% |

**Export.** The trained model is saved as ONNX with 16-bit weights, which halves it to 83 MB. That is small enough to run in a Vercel function without a GPU.

## Use the model yourself

```bash
git clone https://github.com/nafisiqbalneloy/Garbage-Classification-Using-Deep-Learning.git
cd Garbage-Classification-Using-Deep-Learning
pip install -r requirements.txt
python fetch_model.py
```

`fetch_model.py` downloads the [trained model](https://www.kaggle.com/datasets/mdnafisiqbalneloy/garbage-classification-efficientnet-b6-model) from Kaggle. Then, in Python:

```python
from pathlib import Path
from api.index import classify

scores = classify(Path('site/samples/shoes.jpg').read_bytes())
print(max(scores, key=scores.get))  # shoes
```

To check that everything works, run the tests. GitHub also runs them on every push.

```bash
pip install pytest
python -m pytest
```

To train it again, open `Garbage_Train_and_Save.ipynb` on Kaggle or Google Colab. The steps are at the top of the notebook. On a Kaggle T4 GPU the whole run took about 25 minutes.

## What's in this repo

| Path | What it is |
|---|---|
| `Garbage_Classification.ipynb` | The first notebook: a look at the data, training and testing (94.18%) |
| `Garbage_Train_and_Save.ipynb` | The second run, which made the model on the website (94.29%) |
| `api/index.py` | Checks one photo with the model |
| `site/` | The website, in plain HTML, CSS and JavaScript |
| `tests/` | Four small checks that the code still works |
| `fetch_model.py` | Downloads the model before each deploy |

## What it can't do

- It only knows these ten bins. A photo of a cat still lands in one of them.
- It looks at the whole photo, so one item on a plain background works best.
- Recycling rules change from place to place, so check yours.

The photo dataset is shared under the MIT licence by its author.
