# Netflix Dataset EDA Insights

## Dataset Overview

- Total records: 8,807
- Movies: 6,131 (69.6%)
- TV Shows: 2,676 (30.4%)
- Release years covered: 1925-2021
- Date added range: Jan 01, 2008 to Sep 25, 2021

## Key Insights

1. Movies dominate the catalog with 6,131 titles, while TV Shows account for 2,676.
2. Netflix additions accelerated sharply after 2015 and peaked in 2019 with 2,016 titles. The 2021 count is lower because the dataset ends on Sep 25, 2021.
3. The catalog skews recent: the median release year is 2017, and 75.7% of titles were added within five years of release.
4. The leading primary production countries are United States (3,211) and India (1,008).
5. The most common categories are International Movies (2,752) and Dramas (2,427).
6. Mature and teen-oriented ratings are prominent: TV-MA and TV-14 together represent 60.9% of all titles.
7. Movies cluster around feature length, with a median duration of 98 minutes and an interquartile range of 87-114 minutes.
8. TV Shows are usually short-running: the median season count is 1, and 67.0% have one season.
9. Correlations are generally modest. Movie duration has a moderate positive relationship with genre count (about 0.41) and cast count (about 0.34), while most other derived numeric relationships are weak.
10. Data quality is strongest for core identifiers, type, title, release year, listed categories, and description. The most notable missing fields are director (29.9%), country (9.4%), and cast (9.4%).

## Graphs

![Content type distribution](figures/content_type_distribution.png)

![Content added trend](figures/content_added_trend.png)

![Release year distribution](figures/release_year_distribution.png)

![Top primary countries](figures/top_primary_countries.png)

![Top genres](figures/top_genres.png)

![Rating distribution](figures/rating_distribution.png)

![Duration distribution](figures/duration_distribution.png)

![Monthly additions](figures/monthly_additions.png)

![Correlation heatmap](figures/correlation_heatmap.png)
