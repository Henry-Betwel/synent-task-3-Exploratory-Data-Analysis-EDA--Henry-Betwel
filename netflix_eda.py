from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


DATA_PATH = Path("netflix_titles.csv")
OUTPUT_DIR = Path("outputs")
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"

NUMERIC_COLUMNS = [
    "release_year",
    "year_added",
    "content_age_at_add",
    "movie_duration_min",
    "tv_seasons",
    "genre_count",
    "country_count",
    "cast_count",
    "description_length",
]


def _split_count(value: object) -> int:
    if pd.isna(value) or not str(value).strip():
        return 0
    return len([part.strip() for part in str(value).split(",") if part.strip()])


def _primary_country(value: object) -> str:
    if pd.isna(value) or not str(value).strip():
        return "Unknown"
    return str(value).split(",")[0].strip()


def _explode_list_column(df: pd.DataFrame, column: str) -> pd.Series:
    return (
        df[column]
        .dropna()
        .astype(str)
        .str.split(",")
        .explode()
        .str.strip()
        .replace("", np.nan)
        .dropna()
    )


def load_and_prepare_data(path: Path = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # Three movie rows store duration values in the rating column in this CSV.
    duration_in_rating = (
        df["duration"].isna()
        & df["rating"]
        .astype("string")
        .str.contains(r"^\d+\s*min$|^\d+\s*Season", case=False, regex=True, na=False)
    )
    df.loc[duration_in_rating, "duration"] = df.loc[duration_in_rating, "rating"]
    df.loc[duration_in_rating, "rating"] = pd.NA

    df["date_added_clean"] = df["date_added"].astype("string").str.strip()
    df["date_added_dt"] = pd.to_datetime(df["date_added_clean"], errors="coerce")
    df["year_added"] = df["date_added_dt"].dt.year
    df["month_added"] = df["date_added_dt"].dt.month
    df["month_added_name"] = df["date_added_dt"].dt.month_name()

    df["duration_value"] = (
        df["duration"].astype("string").str.extract(r"(\d+)")[0].astype(float)
    )
    df["movie_duration_min"] = np.where(
        df["type"].eq("Movie"), df["duration_value"], np.nan
    )
    df["tv_seasons"] = np.where(df["type"].eq("TV Show"), df["duration_value"], np.nan)
    df["content_age_at_add"] = df["year_added"] - df["release_year"]

    df["genre_count"] = df["listed_in"].apply(_split_count)
    df["country_count"] = df["country"].apply(_split_count)
    df["cast_count"] = df["cast"].apply(_split_count)
    df["description_length"] = df["description"].fillna("").str.len()
    df["primary_country"] = df["country"].apply(_primary_country)
    df["rating_clean"] = df["rating"].fillna("Unknown")

    return df


def save_summary_tables(df: pd.DataFrame) -> dict[str, Path]:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)

    paths = {
        "summary_statistics": TABLE_DIR / "summary_statistics.csv",
        "missing_values": TABLE_DIR / "missing_values.csv",
        "correlation_matrix": TABLE_DIR / "correlation_matrix.csv",
        "content_added_by_year": TABLE_DIR / "content_added_by_year.csv",
        "top_genres": TABLE_DIR / "top_genres.csv",
        "top_primary_countries": TABLE_DIR / "top_primary_countries.csv",
        "rating_distribution": TABLE_DIR / "rating_distribution.csv",
    }

    df[NUMERIC_COLUMNS].describe().T.round(2).to_csv(paths["summary_statistics"])

    missing = pd.DataFrame(
        {
            "missing_count": df.isna().sum(),
            "missing_percent": (df.isna().mean() * 100).round(2),
        }
    ).sort_values("missing_count", ascending=False)
    missing.to_csv(paths["missing_values"])

    df[NUMERIC_COLUMNS].corr(numeric_only=True).round(3).to_csv(
        paths["correlation_matrix"]
    )

    year_type = (
        df.dropna(subset=["year_added"])
        .assign(year_added=lambda x: x["year_added"].astype(int))
        .groupby(["year_added", "type"])
        .size()
        .unstack(fill_value=0)
    )
    year_type["Total"] = year_type.sum(axis=1)
    year_type.to_csv(paths["content_added_by_year"])

    _explode_list_column(df, "listed_in").value_counts().head(20).rename(
        "title_count"
    ).to_csv(paths["top_genres"])

    df.loc[df["primary_country"].ne("Unknown"), "primary_country"].value_counts().head(
        20
    ).rename("title_count").to_csv(paths["top_primary_countries"])

    (
        df.groupby(["rating_clean", "type"])
        .size()
        .unstack(fill_value=0)
        .assign(Total=lambda x: x.sum(axis=1))
        .sort_values("Total", ascending=False)
        .to_csv(paths["rating_distribution"])
    )

    return paths


def _save_current_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def create_visualizations(df: pd.DataFrame) -> dict[str, Path]:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="Set2")

    figure_paths = {
        "content_type_distribution": FIGURE_DIR / "content_type_distribution.png",
        "content_added_trend": FIGURE_DIR / "content_added_trend.png",
        "release_year_distribution": FIGURE_DIR / "release_year_distribution.png",
        "top_primary_countries": FIGURE_DIR / "top_primary_countries.png",
        "top_genres": FIGURE_DIR / "top_genres.png",
        "rating_distribution": FIGURE_DIR / "rating_distribution.png",
        "duration_distribution": FIGURE_DIR / "duration_distribution.png",
        "monthly_additions": FIGURE_DIR / "monthly_additions.png",
        "correlation_heatmap": FIGURE_DIR / "correlation_heatmap.png",
    }

    plt.figure(figsize=(7, 5))
    ax = sns.countplot(data=df, x="type", order=df["type"].value_counts().index)
    ax.set_title("Netflix Content Mix")
    ax.set_xlabel("Content Type")
    ax.set_ylabel("Number of Titles")
    for container in ax.containers:
        ax.bar_label(container, fmt="%d", padding=3)
    _save_current_figure(figure_paths["content_type_distribution"])

    year_type = (
        df.dropna(subset=["year_added"])
        .assign(year_added=lambda x: x["year_added"].astype(int))
        .groupby(["year_added", "type"])
        .size()
        .unstack(fill_value=0)
    )
    ax = year_type.plot(kind="bar", stacked=True, figsize=(12, 6), color=["#66c2a5", "#fc8d62"])
    max_date = df["date_added_dt"].max().strftime("%b %d, %Y")
    ax.set_title(f"Netflix Titles Added by Year (through {max_date})")
    ax.set_xlabel("Year Added")
    ax.set_ylabel("Number of Titles")
    ax.legend(title="Type")
    _save_current_figure(figure_paths["content_added_trend"])

    plt.figure(figsize=(11, 6))
    sns.histplot(
        data=df,
        x="release_year",
        hue="type",
        multiple="stack",
        binwidth=2,
        edgecolor="white",
    )
    plt.title("Release Year Distribution by Content Type")
    plt.xlabel("Release Year")
    plt.ylabel("Number of Titles")
    _save_current_figure(figure_paths["release_year_distribution"])

    top_countries = (
        df.loc[df["primary_country"].ne("Unknown"), "primary_country"]
        .value_counts()
        .head(12)
        .sort_values()
    )
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=top_countries.values, y=top_countries.index, color="#8da0cb")
    ax.set_title("Top Primary Production Countries")
    ax.set_xlabel("Number of Titles")
    ax.set_ylabel("Country")
    _save_current_figure(figure_paths["top_primary_countries"])

    top_genres = _explode_list_column(df, "listed_in").value_counts().head(15).sort_values()
    plt.figure(figsize=(10, 7))
    ax = sns.barplot(x=top_genres.values, y=top_genres.index, color="#a6d854")
    ax.set_title("Top Netflix Categories / Genres")
    ax.set_xlabel("Number of Titles")
    ax.set_ylabel("Category")
    _save_current_figure(figure_paths["top_genres"])

    rating_type = (
        df.groupby(["rating_clean", "type"])
        .size()
        .unstack(fill_value=0)
        .assign(Total=lambda x: x.sum(axis=1))
        .sort_values("Total", ascending=False)
        .head(12)
        .drop(columns="Total")
    )
    ax = rating_type.plot(kind="bar", stacked=True, figsize=(11, 6), color=["#ffd92f", "#e78ac3"])
    ax.set_title("Top Maturity Ratings by Content Type")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Number of Titles")
    ax.tick_params(axis="x", rotation=35)
    ax.legend(title="Type")
    _save_current_figure(figure_paths["rating_distribution"])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(df["movie_duration_min"].dropna(), bins=35, ax=axes[0], color="#66c2a5")
    axes[0].set_title("Movie Duration Distribution")
    axes[0].set_xlabel("Duration in Minutes")
    axes[0].set_ylabel("Number of Movies")

    season_bins = np.arange(0.5, df["tv_seasons"].max() + 1.5, 1)
    sns.histplot(df["tv_seasons"].dropna(), bins=season_bins, ax=axes[1], color="#fc8d62")
    axes[1].set_title("TV Show Season Count Distribution")
    axes[1].set_xlabel("Number of Seasons")
    axes[1].set_ylabel("Number of TV Shows")
    _save_current_figure(figure_paths["duration_distribution"])

    month_order = list(range(1, 13))
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = df["month_added"].value_counts().reindex(month_order).fillna(0)
    plt.figure(figsize=(10, 5))
    ax = sns.barplot(x=month_labels, y=monthly.values, color="#b3b3b3")
    ax.set_title("Titles Added by Month")
    ax.set_xlabel("Month Added")
    ax.set_ylabel("Number of Titles")
    _save_current_figure(figure_paths["monthly_additions"])

    corr = df[NUMERIC_COLUMNS].corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        linewidths=0.5,
        square=True,
    )
    plt.title("Correlation Matrix for Derived Numeric Features")
    _save_current_figure(figure_paths["correlation_heatmap"])

    return figure_paths


def build_insights(df: pd.DataFrame) -> dict[str, object]:
    type_counts = df["type"].value_counts()
    additions_by_year = df.dropna(subset=["year_added"]).groupby("year_added").size()
    peak_year = int(additions_by_year.idxmax())
    peak_count = int(additions_by_year.max())
    adult_rating_count = int(df["rating_clean"].isin(["TV-MA", "TV-14"]).sum())
    top_genres = _explode_list_column(df, "listed_in").value_counts()
    top_country_counts = df.loc[
        df["primary_country"].ne("Unknown"), "primary_country"
    ].value_counts()
    valid_age = df["content_age_at_add"].dropna()

    return {
        "total_titles": len(df),
        "movie_count": int(type_counts.get("Movie", 0)),
        "tv_count": int(type_counts.get("TV Show", 0)),
        "movie_percent": type_counts.get("Movie", 0) / len(df) * 100,
        "tv_percent": type_counts.get("TV Show", 0) / len(df) * 100,
        "date_min": df["date_added_dt"].min().strftime("%b %d, %Y"),
        "date_max": df["date_added_dt"].max().strftime("%b %d, %Y"),
        "release_min": int(df["release_year"].min()),
        "release_max": int(df["release_year"].max()),
        "median_release_year": int(df["release_year"].median()),
        "peak_year": peak_year,
        "peak_count": peak_count,
        "top_country": top_country_counts.index[0],
        "top_country_count": int(top_country_counts.iloc[0]),
        "second_country": top_country_counts.index[1],
        "second_country_count": int(top_country_counts.iloc[1]),
        "top_genre": top_genres.index[0],
        "top_genre_count": int(top_genres.iloc[0]),
        "second_genre": top_genres.index[1],
        "second_genre_count": int(top_genres.iloc[1]),
        "top_rating": df["rating_clean"].value_counts().index[0],
        "top_rating_count": int(df["rating_clean"].value_counts().iloc[0]),
        "adult_rating_percent": adult_rating_count / len(df) * 100,
        "movie_duration_median": float(df["movie_duration_min"].median()),
        "movie_duration_q1": float(df["movie_duration_min"].quantile(0.25)),
        "movie_duration_q3": float(df["movie_duration_min"].quantile(0.75)),
        "tv_season_median": float(df["tv_seasons"].median()),
        "one_season_percent": df.loc[df["type"].eq("TV Show"), "tv_seasons"].eq(1).mean()
        * 100,
        "within_one_year_percent": valid_age.between(0, 1).mean() * 100,
        "within_five_years_percent": valid_age.between(0, 5).mean() * 100,
        "missing_director_percent": df["director"].isna().mean() * 100,
        "missing_country_percent": df["country"].isna().mean() * 100,
        "missing_cast_percent": df["cast"].isna().mean() * 100,
    }


def write_report(df: pd.DataFrame, figure_paths: dict[str, Path]) -> Path:
    insights = build_insights(df)
    report_path = OUTPUT_DIR / "netflix_eda_insights.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    content = f"""# Netflix Dataset EDA Insights

## Dataset Overview

- Total records: {insights["total_titles"]:,}
- Movies: {insights["movie_count"]:,} ({insights["movie_percent"]:.1f}%)
- TV Shows: {insights["tv_count"]:,} ({insights["tv_percent"]:.1f}%)
- Release years covered: {insights["release_min"]}-{insights["release_max"]}
- Date added range: {insights["date_min"]} to {insights["date_max"]}

## Key Insights

1. Movies dominate the catalog with {insights["movie_count"]:,} titles, while TV Shows account for {insights["tv_count"]:,}.
2. Netflix additions accelerated sharply after 2015 and peaked in {insights["peak_year"]} with {insights["peak_count"]:,} titles. The 2021 count is lower because the dataset ends on {insights["date_max"]}.
3. The catalog skews recent: the median release year is {insights["median_release_year"]}, and {insights["within_five_years_percent"]:.1f}% of titles were added within five years of release.
4. The leading primary production countries are {insights["top_country"]} ({insights["top_country_count"]:,}) and {insights["second_country"]} ({insights["second_country_count"]:,}).
5. The most common categories are {insights["top_genre"]} ({insights["top_genre_count"]:,}) and {insights["second_genre"]} ({insights["second_genre_count"]:,}).
6. Mature and teen-oriented ratings are prominent: TV-MA and TV-14 together represent {insights["adult_rating_percent"]:.1f}% of all titles.
7. Movies cluster around feature length, with a median duration of {insights["movie_duration_median"]:.0f} minutes and an interquartile range of {insights["movie_duration_q1"]:.0f}-{insights["movie_duration_q3"]:.0f} minutes.
8. TV Shows are usually short-running: the median season count is {insights["tv_season_median"]:.0f}, and {insights["one_season_percent"]:.1f}% have one season.
9. Correlations are generally modest. Movie duration has a moderate positive relationship with genre count (about 0.41) and cast count (about 0.34), while most other derived numeric relationships are weak.
10. Data quality is strongest for core identifiers, type, title, release year, listed categories, and description. The most notable missing fields are director ({insights["missing_director_percent"]:.1f}%), country ({insights["missing_country_percent"]:.1f}%), and cast ({insights["missing_cast_percent"]:.1f}%).

## Graphs

![Content type distribution]({figure_paths["content_type_distribution"].relative_to(OUTPUT_DIR).as_posix()})

![Content added trend]({figure_paths["content_added_trend"].relative_to(OUTPUT_DIR).as_posix()})

![Release year distribution]({figure_paths["release_year_distribution"].relative_to(OUTPUT_DIR).as_posix()})

![Top primary countries]({figure_paths["top_primary_countries"].relative_to(OUTPUT_DIR).as_posix()})

![Top genres]({figure_paths["top_genres"].relative_to(OUTPUT_DIR).as_posix()})

![Rating distribution]({figure_paths["rating_distribution"].relative_to(OUTPUT_DIR).as_posix()})

![Duration distribution]({figure_paths["duration_distribution"].relative_to(OUTPUT_DIR).as_posix()})

![Monthly additions]({figure_paths["monthly_additions"].relative_to(OUTPUT_DIR).as_posix()})

![Correlation heatmap]({figure_paths["correlation_heatmap"].relative_to(OUTPUT_DIR).as_posix()})
"""
    report_path.write_text(content, encoding="utf-8")
    return report_path


def write_notebook(df: pd.DataFrame, figure_paths: dict[str, Path]) -> Path:
    insights = build_insights(df)
    figure_markdown = "\n\n".join(
        [
            f"### {name.replace('_', ' ').title()}\n\n![{name}]({path.as_posix()})"
            for name, path in figure_paths.items()
        ]
    )

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# Netflix Dataset Exploratory Data Analysis (EDA)\n",
                "\n",
                "Objective: identify trends and patterns in the Netflix catalog using summary statistics, correlation analysis, and visual exploration.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "from IPython.display import Image, Markdown, display\n",
                "\n",
                "from netflix_eda import (\n",
                "    NUMERIC_COLUMNS,\n",
                "    build_insights,\n",
                "    create_visualizations,\n",
                "    load_and_prepare_data,\n",
                "    save_summary_tables,\n",
                ")\n",
                "\n",
                "df = load_and_prepare_data()\n",
                "df.head()\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Dataset Structure and Summary Statistics"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "print(f\"Rows: {df.shape[0]:,}\")\n",
                "print(f\"Columns: {df.shape[1]:,}\")\n",
                "display(df.dtypes.rename('dtype').to_frame())\n",
                "display(df[NUMERIC_COLUMNS].describe().T.round(2))\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "missing = pd.DataFrame({\n",
                "    'missing_count': df.isna().sum(),\n",
                "    'missing_percent': (df.isna().mean() * 100).round(2),\n",
                "}).sort_values('missing_count', ascending=False)\n",
                "display(missing)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Trend Identification"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "year_type = (\n",
                "    df.dropna(subset=['year_added'])\n",
                "      .assign(year_added=lambda x: x['year_added'].astype(int))\n",
                "      .groupby(['year_added', 'type'])\n",
                "      .size()\n",
                "      .unstack(fill_value=0)\n",
                ")\n",
                "year_type['Total'] = year_type.sum(axis=1)\n",
                "display(year_type)\n",
            ],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Correlation Analysis"],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": ["display(df[NUMERIC_COLUMNS].corr(numeric_only=True).round(3))\n"],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": ["## Graphs\n\n", figure_markdown],
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## Insights\n",
                "\n",
                f"- The dataset contains {insights['total_titles']:,} titles: {insights['movie_count']:,} movies ({insights['movie_percent']:.1f}%) and {insights['tv_count']:,} TV Shows ({insights['tv_percent']:.1f}%).\n",
                f"- Additions peaked in {insights['peak_year']} with {insights['peak_count']:,} titles. The 2021 count should be read as partial because the data ends on {insights['date_max']}.\n",
                f"- The catalog is recent overall: the median release year is {insights['median_release_year']}, and {insights['within_five_years_percent']:.1f}% of titles were added within five years of release.\n",
                f"- The leading primary production countries are {insights['top_country']} and {insights['second_country']}.\n",
                f"- The most common categories are {insights['top_genre']} and {insights['second_genre']}.\n",
                f"- TV-MA and TV-14 together represent {insights['adult_rating_percent']:.1f}% of titles.\n",
                f"- Movie duration is centered around {insights['movie_duration_median']:.0f} minutes, while TV Shows usually have one season.\n",
                "- Correlations are mostly weak, with the clearest non-trivial relationships appearing between movie duration, genre count, and cast count.\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Rebuild tables and graphs if the dataset changes.\n",
                "save_summary_tables(df)\n",
                "create_visualizations(df)\n",
            ],
        },
    ]

    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    notebook_path = Path("Explorer.ipynb")
    notebook_path.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
    return notebook_path


def main() -> None:
    df = load_and_prepare_data()
    table_paths = save_summary_tables(df)
    figure_paths = create_visualizations(df)
    report_path = write_report(df, figure_paths)
    notebook_path = write_notebook(df, figure_paths)

    print(f"Loaded {len(df):,} Netflix titles")
    print(f"Wrote {len(table_paths)} tables to {TABLE_DIR}")
    print(f"Wrote {len(figure_paths)} figures to {FIGURE_DIR}")
    print(f"Wrote report to {report_path}")
    print(f"Wrote notebook to {notebook_path}")


if __name__ == "__main__":
    main()
