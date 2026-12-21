# Share datasets and experiments between computers

Set `DRNB_HOME` on each computer to the local path of the same directory. A network mount or a
folder managed by a sync client works if you can list the directory, open files and save changes
there. Use a filesystem path, such as the one shown by your file manager. A sharing URL won't work.

You can prepare a dataset on one computer and read it on another. Keep a separate checkout and
Python environment on each computer. To run a new fit, install the plugins it needs on the computer
that will run it.

## Set the path

For a first test, create an empty folder named `drnb-check` in the shared location. Wait for
it to appear on both computers. Substitute the path visible on each computer in the examples
below. In WSL, use the Linux path to the mounted folder. If the folder is missing, check the
mount or sync client before creating anything at that path.

In Bash or Zsh, set the variable in the shell that will launch Python or Jupyter.

```sh
export DRNB_HOME="/path/to/shared folder/drnb-check"
```

In PowerShell, use the corresponding Windows path.

```powershell
$env:DRNB_HOME = 'C:\path\to\shared folder\drnb-check'
```

Those settings last for the current shell and its child processes. To keep the setting, use your
user environment or the startup file read by your launcher. A script, an IDE and an interactive
terminal may read different settings. Restart the launcher and any running kernels after a change.

Check the path in the Python session you intend to use on each computer.

```python
from drnb.io import get_path

print(get_path())
```

## Check both directions

Use the empty test folder for the following example. If you use a sync client, wait for it to
finish on both computers before each switch. A checkpoint contains several files that can
arrive at different times.

On the first computer, prepare Iris and fit PCA. Keep the printed score for comparison.

```python
from sklearn.datasets import load_iris

from drnb.experiment import Experiment
from drnb.io.dataset import require_new_datasets
from drnb.io.pipeline import create_data_pipeline

require_new_datasets("iris")
iris = load_iris(as_frame=True)
pipeline = create_data_pipeline("npy", target_export="feather")
pipeline.run("iris", iris.data, target=iris.target)

exp = Experiment(name="iris-pca", datasets=["iris"])
exp.add_method("pca")
exp.add_evaluations([("rte", {"random_state": 42})])
exp.run()
print(exp.to_df())
```

On the second computer, reopen the dataset and saved fit. Expect 150 rows, four features and 50
labels per class. Check the score and the coordinate shape `(150, 2)`. Save a copy under a new
name to check the return trip.

```python
from drnb.experiment import read_experiment
from drnb.io.dataset import read_dataset

data, labels = read_dataset("iris")
print(data.shape, labels["target"].value_counts())

exp = read_experiment("iris-pca")
print(exp.to_df())
print(exp.result("pca", "iris")["coords"].shape)
exp.save("iris-return")
```

On the first computer, open the copy and check the score and coordinate shape again.

```python
from drnb.experiment import read_experiment

returned = read_experiment("iris-return")
print(returned.to_df())
print(returned.result("pca", "iris")["coords"].shape)
```

## Use a shared collection

Set `DRNB_HOME` to the collection on each computer. If you're moving an existing collection, copy
it first and keep the originals until you've checked the shared copy.

- Keep `data/` (features, labels and preparation records), `nn/` and `triplets/` together. Neighbor
  indices and triplets refer to feature rows by position. Reordering the data invalidates them.
- Copy the entire `experiments/<name>/` directory for each run you want to keep. To
  [resume an experiment](experiment-checkpointing.md), open it with `read_experiment(name)`
  and call `run()` on that object. A new `Experiment` with the same name can overwrite the run.
  Changing `DRNB_HOME` won't redirect an experiment you've already opened.
- Finish writing a dataset or experiment on one computer before updating it on another. If a
  checkpoint looks incomplete, check for files still syncing before you resume it.
- With streamed folders, opening an array may download the whole file. To reclaim space after
  syncing, use the client's option to remove the local download. Deleting the file can delete it
  everywhere.
