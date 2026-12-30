from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

import numpy as np

import drnb.io as nbio
import drnb.io.dataset as dataio
from drnb.embed import (
    check_embed_method,
    embedder,
    get_coords,
    get_embedder_name,
)
from drnb.embed.base import Embedder
from drnb.embed.context import EmbedContext
from drnb.embed.factory import (
    EmbedderFactory,
    Initializable,
    create_embedder,
    create_single_embedder,
)
from drnb.embed.version import get_embedder_version_info
from drnb.eval.base import EmbeddingEval, EvalResults, evaluate_embedding
from drnb.eval.factory import create_evaluators
from drnb.io.embed import create_embed_exporter
from drnb.log import log, log_verbosity
from drnb.types import ActionConfig, EmbedConfig, PipelineResult
from drnb.util import as_action_list, dts_to_str

if TYPE_CHECKING:
    from drnb.plot.protocol import PlotterProtocol


@dataclass
class EmbedPipelineExporter:
    """Exporter for embedded data and data useful for evaluation (e.g neighbors)."""

    out_types: list[str] = field(default_factory=list)
    export_dict: dict = field(default_factory=dict)

    def cache_data(
        self,
        requirers: Sequence[EmbeddingEval | PlotterProtocol],
        embedding_result: Mapping[str, Any],
        ctx: EmbedContext,
    ):
        """Collect derived data for this embedding's export."""
        # A failed evaluation can leave paths from a previous run awaiting export.
        self.export_dict.clear()
        embed_coords = embedding_result["coords"]
        triplet_requests = []

        for requirer in requirers:
            requires = requirer.requires()
            if requires is None or not requires:
                continue
            if isinstance(requires, dict):
                requires = [requires]
            for require in requires:
                require_name = require.get("name", "unknown")
                if require_name == "triplets":
                    if require not in triplet_requests:
                        self.cache_triplets(require, embed_coords, ctx)
                        triplet_requests.append(require)
                elif require_name == "neighbors":
                    self.cache_neighbors(require, embed_coords, ctx)
                else:
                    log.info("Don't know how to cache %s, skipping", require_name)

    def cache_triplets(
        self, require: dict, embed_coords: np.ndarray, ctx: EmbedContext
    ):
        """Refresh distances on the input sample for this embedding."""
        from drnb.eval._triplets import EMBEDDING_METRIC
        from drnb.triplets import TripletsRequest, find_triplet_files

        if ctx.experiment_name is None:
            raise ValueError("Caching embedding triplets requires an experiment name")
        if ctx.input_cache_name is None:
            return
        samples = find_triplet_files(
            name=ctx.input_cache_name,
            n_triplets_per_point=require["n_triplets_per_point"],
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.triplet_sub_dir,
            metric=require["metric"],
            seed=require["random_state"],
        )
        if not samples:
            return

        sample = samples[0]
        triplets_request = TripletsRequest(
            n_triplets_per_point=sample.n_triplets_per_point,
            seed=sample.seed,
            metric=EMBEDDING_METRIC,
        )
        # Refresh the format a reader will select on reopening the experiment.
        existing = find_triplet_files(
            name=ctx.embed_triplets_name,
            n_triplets_per_point=sample.n_triplets_per_point,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.experiment_name,
            metric=EMBEDDING_METRIC,
            seed=sample.seed,
        )
        if existing:
            triplets_request.file_types = [
                existing[0].idx_path.suffix.removeprefix(".")
            ]
        triplet_output_paths = triplets_request.create_triplets(
            embed_coords,
            dataset_name=ctx.embed_triplets_name,
            triplet_dir=ctx.experiment_name,
            drnb_home=ctx.drnb_home,
            indices=sample.read_indices(),
        )

        if "triplets" not in self.export_dict:
            self.export_dict["triplets"] = []
        self.export_dict["triplets"].append(
            {
                "request": triplets_request,
                "paths": nbio.stringify_paths(triplet_output_paths),
            }
        )

    def cache_neighbors(
        self, require: dict, embed_coords: np.ndarray, ctx: EmbedContext
    ):
        """Reuse an exact embedding graph only for the same ordered coordinates."""
        from drnb.eval.nbrpres import neighbor_search_width
        from drnb.neighbors.compute import create_neighbors_request
        from drnb.neighbors.store import find_candidate_neighbors_info

        width = neighbor_search_width(
            require.get("neighbor_sizes", [require["n_neighbors"]]),
            embed_coords.shape[0],
            require.get("include_self", False),
        )
        if not width:
            return
        if ctx.experiment_name is None:
            raise ValueError("Caching embedding neighbors requires an experiment name")
        embedding_metric = require.get("embedding_metric", require["metric"])
        neighbors_info = find_candidate_neighbors_info(
            name=ctx.embed_nn_name,
            embedding_coords=embed_coords,
            n_neighbors=width,
            metric=embedding_metric,
            exact=True,
            return_distance=True,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.experiment_name,
        )

        if neighbors_info:
            return

        neighbors_info = find_candidate_neighbors_info(
            name=ctx.input_cache_name,
            n_neighbors=width,
            metric=require["metric"],
            exact=True,
            return_distance=False,
            drnb_home=ctx.drnb_home,
            sub_dir=ctx.nn_sub_dir,
        )
        if not neighbors_info:
            return

        # create_neighbors_request adds a column for self.
        neighbors_request = create_neighbors_request(
            {"n_neighbors": width - 1, "metric": embedding_metric}
        )
        if neighbors_request is None:
            return
        neighbors_output_paths = neighbors_request.create_neighbors(
            embed_coords,
            dataset_name=ctx.embed_nn_name,
            embedding=True,
            nbr_dir=ctx.experiment_name,
            drnb_home=ctx.drnb_home,
        )
        if not neighbors_output_paths:
            return

        if "neighbors" not in self.export_dict:
            self.export_dict["neighbors"] = []
        self.export_dict["neighbors"].append(
            {
                "request": neighbors_request,
                "paths": nbio.stringify_paths(neighbors_output_paths),
            }
        )

    def export(self, embedding_result: PipelineResult, ctx: EmbedContext):
        """Export the embedded data."""
        metadata = {}
        if "evaluations" in embedding_result:
            metadata["evaluations"] = embedding_result["evaluations"]
        if self.out_types is not None:
            exporters = create_embed_exporter(
                embed_method_label=ctx.embed_method_label,
                out_type=self.out_types,
                sub_dir=ctx.experiment_name,
                suffix=None,
                create_sub_dir=True,
                drnb_home=ctx.drnb_home,
                verbose=True,
            )
            for exporter in exporters:
                # Evaluations and chain versions are records. NPY would
                # pickle them as object arrays that read_npy cannot load.
                kind = exporter.file_exporter.file_type
                payload = embedding_result
                if kind in ("csv", "npy"):
                    payload = embedding_result.copy()
                    payload.pop("evaluations", None)
                    if "version_info" in payload:
                        versions = payload["version_info"]
                        metadata["version_info"] = versions
                        # Keep existing scalar package and version NPY files.
                        if kind == "csv" or isinstance(versions, list):
                            del payload["version_info"]
                exporter.export(name=ctx.dataset_name, embedded=payload)

        self.export_dict.update(metadata)

        if self.export_dict:
            nbio.write_json(
                self.export_dict,
                name=ctx.dataset_name,
                suffix=ctx.embed_method_label,
                drnb_home=ctx.drnb_home,
                sub_dir=ctx.experiment_name,
                create_sub_dir=True,
                verbose=True,
            )
            self.export_dict.clear()


@dataclass
class EmbedderPipeline:
    """Pipeline for embedding data and evaluating the embedding. The pipeline can
    include multiple evaluators and plotters."""

    embed_method_name: str
    # a way to refer to a specific parameterization of an embedding method,
    # e.g. the method might be umap, but you may want to refer to it as densvis
    embed_method_variant: str = ""
    reader: dataio.DatasetReader = field(default_factory=dataio.DatasetReader)
    embedder: Embedder | list[Embedder] = field(default_factory=list)
    evaluators: list[EmbeddingEval] = field(default_factory=list)
    plotters: list[PlotterProtocol] = field(default_factory=list)
    exporter: EmbedPipelineExporter | None = None
    verbose: bool = False
    pipeline_name: str | None = None

    def run_many(
        self, dataset_names: list[str], verbose: bool | None = None
    ) -> dict[str, PipelineResult]:
        """Run the pipeline on multiple datasets. Returns a dictionary mapping from the
        dataset name to the embedding result."""
        if verbose is None:
            verbose = self.verbose
        with log_verbosity(verbose):
            results = {}
            for dataset_name in dataset_names:
                log.info("Running %s", dataset_name)
                results[dataset_name] = self._run(dataset_name)
        return results

    def run(self, dataset_name: str, verbose: bool | None = None) -> PipelineResult:
        """Read a prepared dataset and fit it again on every call.

        This loads features and any available targets. By default the fit
        stays in memory. Set ``export`` in ``create_pipeline`` to write files,
        or use ``drnb.experiment.Experiment`` for a resumable comparison.

        The result stores the final coordinates under ``coords``. For a custom
        embedder returning a tuple, the pipeline uses only its first element.
        Return a dictionary with named fields to keep extra diagnostics.

        Matching triplet evaluations, colors and plots share one sample.
        By default they reuse saved pairs or draw repeatable pairs on a miss.
        """
        if verbose is None:
            verbose = self.verbose
        with log_verbosity(verbose):
            return self._run(dataset_name)

    def _embed(self, x: np.ndarray, ctx: EmbedContext) -> PipelineResult:
        """Keep the final fit and the version reported by each step."""
        reported_versions = {}
        if isinstance(self.embedder, list):
            result = None
            for index, step in enumerate(self.embedder):
                # The first step owns its initializer. Later steps start from
                # the preceding fit on this dataset.
                if result is not None:
                    cast(Initializable, step).precomputed_init = get_coords(result)
                result = step.embed(x, ctx=ctx)
                if isinstance(result, dict) and "version_info" in result:
                    reported_versions[index] = result["version_info"]
        else:
            result = self.embedder.embed(x, ctx=ctx)
            if isinstance(result, dict) and "version_info" in result:
                return cast(PipelineResult, result)

        if result is None:
            raise ValueError("An embedding pipeline needs at least one method")
        versions = get_embedder_version_info(
            self.embedder, self.embed_method_name, reported_versions=reported_versions
        )
        if isinstance(result, dict):
            return cast(PipelineResult, result | {"version_info": versions})
        return {"coords": get_coords(result), "version_info": versions}

    def _run(self, dataset_name: str) -> PipelineResult:
        if self.pipeline_name is None:
            self.pipeline_name = f"pipeline-{dts_to_str()}"

        ctx = EmbedContext(
            embed_method_name=self.embed_method_name,
            embed_method_variant=self.embed_method_variant,
            dataset_name=dataset_name,
            drnb_home=nbio.get_path(self.reader.drnb_home).absolute(),
            data_sub_dir=self.reader.sub_dir,
            data_suffix=self.reader.data_suffix,
            target_suffix=self.reader.target_suffix,
            experiment_name=self.pipeline_name,
        )
        log.info("Getting dataset %s", ctx.dataset_name)
        x, y = self.reader.read_data(ctx.dataset_name)
        input_digest = (
            dataio.prepared_input_digest(
                ctx.dataset_name, ctx.drnb_home, ctx.data_sub_dir
            )
            if ctx.input_cache_name is not None
            else None
        )

        log.info("Embedding")
        embedding_result = self._embed(x, ctx)

        if self.exporter is not None:
            log.info("Caching data")
            self.exporter.cache_data(
                self.evaluators + self.plotters, embedding_result, ctx
            )

        log.info("Evaluating")
        run_ctx = ctx.for_diagnostics(x, get_coords(embedding_result))
        evaluations = evaluate_embedding(
            self.evaluators, x, embedding_result, ctx=run_ctx
        )
        if evaluations:
            embedding_result["evaluations"] = evaluations

        if self.exporter is not None:
            log.info("Exporting")
            self.exporter.export(embedding_result=embedding_result, ctx=ctx)

        if self.plotters:
            log.info("Plotting")
            for plotter in self.plotters:
                plotter.plot(embedding_result, data=x, y=y, ctx=run_ctx)

        ctx.input_digest = input_digest
        embedding_result["context"] = ctx
        return embedding_result


def create_exporter(
    export: str | list[str] | bool | None,
) -> EmbedPipelineExporter | None:
    """Create an exporter for the pipeline, using the file types specified in `export`.
    If `export` is None, no exporter is created. If `export` is True, the default file
    type is used (pkl)."""
    if export is not None:
        if not isinstance(export, (list, tuple)):
            if isinstance(export, bool):
                if export:
                    export = ["pkl"]
                else:
                    export = None
            else:
                export = [export]
    if export is not None:
        return EmbedPipelineExporter(
            out_types=export,
        )
    return None


def create_pipeline(
    method: EmbedConfig | ActionConfig | list | Callable,
    data_config: dict | None = None,
    plot: bool | dict | str = True,
    eval_metrics: ActionConfig | Sequence[ActionConfig] | None = None,
    export: str | list[str] | bool | None = None,
    verbose: bool = False,
    embed_method_variant: str = "",
) -> EmbedderPipeline:
    """Choose how to fit, score and display a prepared dataset.

    Parameters
    ----------
    method : str, tuple, EmbedConfig, callable or list
        An embedding method or a chain such as
        ``["pca", ("rescale", {"max_coord": 3.5})]``. Each later step
        takes the original features and starts from the preceding coordinates.
    data_config : dict, optional
        DatasetReader options. Use ``{"drnb_home": home}`` to read from
        a collection other than the current DRNB_HOME.
    plot : bool, dict or str
        Pass False to skip display or a dictionary to customize the plot.
    eval_metrics : str, tuple or sequence, optional
        A metric name, a (name, options) pair or a sequence of these.
        Omit for an unscored fit. Plot color_by and extras take the same forms.
    export : str, list of str or bool, optional
        Use "npy" or "csv" to write coordinates and a JSON report under
        the pipeline name in the data home. By default no fit is exported.
    verbose : bool
        Log the steps of each run.
    embed_method_variant : str
        Distinguish parameter settings in the output filenames.

    Returns
    -------
    EmbedderPipeline
        Call ``run(name)`` for one fit or ``run_many(names)`` for a dictionary
        of fits keyed by dataset name.
    """
    if data_config is None:
        data_config = {}
    reader = dataio.DatasetReader(**data_config)
    _embedder = create_embedder(method)
    evaluators = create_evaluators(eval_metrics)
    plotters = []
    if plot:
        from drnb.plot.factory import create_plotters

        plotters = create_plotters(plot)
    exporter = create_exporter(export)

    return EmbedderPipeline(
        embed_method_name=get_embedder_name(method),
        embed_method_variant=embed_method_variant,
        reader=reader,
        embedder=_embedder,
        evaluators=evaluators,
        plotters=plotters,
        exporter=exporter,
        verbose=verbose,
    )


def diag_plots(metric: str = "euclidean") -> list[ActionConfig]:
    """Return default diagnostic color-by plots as ActionConfigs for the plot factory.

    - `ko`: k-occurrence (hubness) with Spectral palette.
    - `so`: s-occurrence (mutual hubness) with Spectral palette.
    - `lid`: local intrinsic dimensionality (Levina-Bickel) with Spectral palette.
    - `nbrpres`: neighbor preservation, Spectral palette.
    - `rte`: random triplet evaluation, Spectral palette.
    """
    # Keep the recipe editable, including the palette and sample sizes.
    plots: list[ActionConfig] = [
        (
            name,
            {
                "n_neighbors": 15,
                "metric": metric,
                "color_scale": {"palette": "Spectral"},
            },
        )
        for name in ("ko", "so", "lid", "nbrpres")
    ]
    plots.append(
        (
            "rte",
            {
                "n_triplets_per_point": 5,
                "metric": metric,
                "color_scale": {"palette": "Spectral"},
            },
        )
    )
    return plots


def extra_plots(metric: str = "euclidean") -> list[ActionConfig]:
    """Create some extra diagnostic plots. These are not scatterplots of the embedded
    coordinates. Plots are:

    - `nnphist` -- a histogram of the nearest neighbor preservation values.
    - `rthist` -- a histogram of the random triplet preservation values.
    - `rpscatter` -- a scatter plot of embedded against ambient distances. Each
    triplet contributes two distance pairs, ten per point by default.
    - `lidhist` -- a histogram of the local intrinsic dimensionality (using the
    Levina-Bickel method).
    """
    return [
        ("nnphist", {"metric": metric}),
        ("rthist", {"metric": metric}),
        ("rpscatter", {"metric": metric}),
        ("lidhist", {"metric": metric}),
    ]


def standard_metrics() -> list[ActionConfig]:
    """Return triplet accuracy, pair correlation and neighbor overlap settings.

    The last evaluator uses Euclidean distances at 15, 50 and 150 peers.
    It expects saved input neighbors including self for the largest feasible
    size. Sizes larger than the number of other rows get NaN.
    """
    return [
        "rte",
        "rpc",
        ("nnp", {"n_neighbors": [15, 50, 150]}),
    ]


def standard_pipeline(
    method: EmbedConfig | str | list | tuple | EmbedderFactory,
    *,
    params: dict | None = None,
    verbose: bool = False,
    extra_eval: ActionConfig | Sequence[ActionConfig] | None = None,
    extra_plot: bool | dict | str | None = None,
) -> EmbedderPipeline:
    """Configure the scores and plots used by standard_run for repeated use.

    Call ``run(name)`` on the returned pipeline for each prepared dataset.
    ``extra_eval`` adds scores. ``extra_plot`` sets the plot options for every
    fit, with False disabling display.
    """
    method = check_embed_method(method, params)

    plot = True if extra_plot is None else extra_plot
    metrics = standard_metrics() + as_action_list(extra_eval)
    return create_pipeline(
        method=method,
        eval_metrics=metrics,
        plot=plot,
        verbose=verbose,
    )


def standard_run(
    method: EmbedConfig | str | list | tuple | EmbedderFactory,
    dataset: str,
    *,
    params: dict | None = None,
    verbose: bool = False,
    extra_eval: ActionConfig | Sequence[ActionConfig] | None = None,
    extra_plot: bool | dict | str | None = None,
) -> PipelineResult:
    """Fit one method or chain on a prepared dataset in DRNB_HOME.

    The standard scores are random triplet accuracy, random pair correlation
    and Euclidean neighbor preservation at 15, 50 and 150 peers. Prepare
    an input graph for the largest feasible size. The data pipeline adds
    the self column. Iris has 149 other rows per point, so its score at
    150 is NaN. A missing triplet sample is drawn on demand.

    Pass ``extra_plot=False`` to skip display. Use ``extra_eval`` to append scores.
    Each call fits the data afresh. To resume a fit, use ``Experiment``.

    Returns
    -------
    PipelineResult
        A dictionary with coordinates, scores, dataset context and version
        information. For a chain, version_info lists one entry per step.
        Pass the result to drnb.plot.plot_embedding to display it later.

    Examples
    --------
    Prepare Iris with the data pipeline notebook or the example in
    ``drnb.io.pipeline.create_data_pipeline`` first.

    >>> from math import isfinite, isnan
    >>> from drnb.embed.pipeline import standard_run
    >>> result = standard_run("pca", "iris", extra_plot=False)
    >>> result["coords"].shape
    (150, 2)
    >>> scores = result["evaluations"]
    >>> [score.label for score in scores if not isfinite(score.value)]
    ['nnp-150-noself-euclidean']
    >>> isnan(scores[-1].value)
    True
    """
    return standard_pipeline(
        method,
        params=params,
        extra_eval=extra_eval,
        extra_plot=extra_plot,
        verbose=verbose,
    ).run(dataset)


def standard_eval(
    method: EmbedConfig | str | list | tuple | EmbedderFactory,
    dataset: str,
    *,
    params: dict | None = None,
    verbose: bool = False,
    extra_eval: ActionConfig | Sequence[ActionConfig] | None = None,
    extra_plot: bool | dict | str | None = None,
) -> EvalResults:
    """Fit with standard_run and return only the scores.

    Pass ``extra_plot=False`` to skip display. In a notebook, display the
    scores directly for a grouped table or use ``scores.compact()`` for one
    row. If you already have a standard_run result, use
    ``result["evaluations"]`` to avoid fitting again.
    """
    return standard_run(
        method,
        dataset,
        params=params,
        extra_eval=extra_eval,
        extra_plot=extra_plot,
        verbose=verbose,
    )["evaluations"]


def embed(data, method, params=None):
    """Fit a single method directly on a feature matrix.

    The return type depends on the method. Use ``get_coords`` to extract
    coordinates from an array, tuple or dictionary. For chains and scores
    on a prepared dataset, see ``create_pipeline``.

    Examples
    --------
    PCA on an in-memory array needs no data home.

    >>> import numpy as np
    >>> from drnb.embed import get_coords
    >>> from drnb.embed.pipeline import embed
    >>> x = np.array([[0, 1, 2], [2, 3, 4], [0, 0, 1]])
    >>> get_coords(embed(x, "pca")).shape
    (3, 2)
    """
    if isinstance(method, list):
        raise ValueError(
            "embed() accepts a single method. For a chain, use create_pipeline() "
            "with options on each step."
        )
    return create_single_embedder(embedder(method, params=params)).embed(data)
