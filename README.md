# CommunityTopicRadar

CommunityTopicRadar analyses a public question-and-answer community for the people who run it.
It scrapes Cross Validated (stats.stackexchange.com) through the Stack Exchange API, stores the
posts in PostgreSQL or SQLite, and reports topics, trends, unanswered areas, author segments and
unusual days, with short topic briefs written by a language model.

Python 3.11, no GPU and no account needed. PostgreSQL 16 is optional.

![Dashboard](reports/screenshots/dashboard_overview.png)

## Results

From the 6,500 newest questions on 2026-11-05. The data is in `data/snapshot`, and CI rebuilds
these numbers from it.

<!-- results:start -->
| | Result |
|---|---|
| Data | 6,500 questions, 7,828 answers, 5,025 authors, 1,204 tags, 2024-09-23 to 2026-11-05 |
| Rising or falling terms, week over week | 0 of 89 after correction (20 posts, then 22). The largest rise, “effects”, went from 1 to 7 posts: p = 0.047, corrected q = 1.00 |
| The same over 28 days | 0 of 670 after correction (85 posts, then 83) |
| Largest content gaps | lasso (47% answered), difference-in-difference (30% answered), classification (46% answered) |
| NMF topics | 9; 3 of 6 starting points gave this same solution, the best found |
| K-Means silhouette | 0.394 with 8 clusters on every author; 0.399 without DBSCAN's noise points |
| DBSCAN silhouette | 0.826 with 2 clusters on every author; 0.836 without its 48 noise points (1.0%) |
| Author segments | 246 answerer, 9 asker, 5 champion, 4,765 occasional |
| Unusual days | 47 by robust z-score, 24 by IsolationForest, 8 by both (13% agreement) |
| Topic briefs | 9 of 9 written by Qwen/Qwen2.5-7B-Instruct |
| SQLite and PostgreSQL | 19 output files compared, 0 differences; whole pipeline 17.5 s and 18.4 s |
<!-- results:end -->

What they say:

- **There is no trend to report.** The site gets about 20 questions a week, too few to separate a
  rising term from chance. An earlier version called "effects" a +600% trend. That was 1 post
  growing to 7, the largest of the many changes it compared.
- **The community is shrinking.** It had 539 questions in November 2024 and 86 in October 2026.
- **DBSCAN's high silhouette is not a better segmentation.** It puts almost everyone in one
  cluster. K-Means scores lower on the same points but separates the few people who answer most
  questions from the many who ask once.

![Content gaps](reports/screenshots/dashboard_gaps.png)

## How it works

```text
Stack Exchange API -> scrape -> PostgreSQL or SQLite -> analyze -> brief -> export -> dashboard
```

- **Trends** (`analysis/topics.py`): compares the last seven full days with the seven before.
  Each term with at least five posts gets a Fisher exact test, and all of them together a
  Benjamini-Hochberg correction. A term that had no posts before is "new", without a percentage.
- **Topics** (`analysis/topics.py`): TF-IDF and NMF. The number of topics is the elbow of the
  reconstruction error, and the best of six starting points is kept.
- **Content gaps** (`analysis/content_gap.py`): tags with many posts and views but few answers.
  "Answered" is Stack Exchange's definition: an accepted or upvoted answer.
- **Segments** (`analysis/segments.py`): K-Means on eight activity features, and DBSCAN scored on
  the same points.
- **Unusual days** (`analysis/anomaly.py`): a 28-day median with a robust z-score, and an
  IsolationForest.
- **Briefs** (`brief.py`): the model writes what a topic is about and one action. It may not
  write figures: the sentence with the numbers is filled in from `reports/topic_stats.csv`. A
  draft with an amount or a trend in it is sent back, and a fixed template is used if four fail.
  Each brief in [topic_briefs.md](reports/topic_briefs.md) names its author.

## Run it

```bash
make setup
make all         # committed dataset: ingest, analyze, brief, export
make dashboard
make test lint
make verify      # rebuild everything and compare it with the committed results
make refresh     # scrape the newest posts instead
```

On PostgreSQL:

```bash
docker run -d --name ctr -e POSTGRES_PASSWORD=ctr -e POSTGRES_DB=community -p 5436:5432 postgres:16
.venv/bin/python scripts/verify_results.py \
  --postgres postgresql+psycopg2://postgres:ctr@localhost:5436/community
```

Set `DATABASE_URL` to use it for everything else. `.env.example` lists the other settings,
including a fixed scrape window (`SCRAPE_FROM`, `SCRAPE_TO`) and the language model: any server
with an OpenAI-compatible API works. The committed briefs came from Qwen2.5-7B-Instruct on a
rented GPU.

A [weekly GitHub job](.github/workflows/scheduled-scrape.yml) scrapes the live API and stops if
the row counts or the newest date look wrong. The
[run on 2026-12-24](https://github.com/AbhiramCommits/CommunityTopicRadar/actions/runs/51579838787)
read 6,500 questions up to 2026-12-23 and 7,958 answers. [SQL_EXAMPLES.md](SQL_EXAMPLES.md) has five queries
for analysts, and `exports/` has a star schema with DAX measures.

## What is checked, and what is not

- Checked in CI: all results rebuild from the committed data, and SQLite and PostgreSQL give the
  same files. The trend test finds a planted rise and rarely finds one in random data.
- Checked in CI: the figures in every brief match the data, and this page matches the reports.
- Not checked: whether the briefs' prose and advice are good. No person has reviewed them.
- Not checked: which unusual days are real events. No day is labelled, so the table shows only
  how far two methods agree.
- Not checked: the export and its DAX measures in Power BI itself.

## Limitations

- Votes, views and answers keep changing on the live site. A new scrape of the same dates gives
  slightly different numbers, which is why the data is committed.
- New posts have had less time to collect views and answers, so recent days and new tags look
  weaker than they are.
- Only people who post are visible. Readers who never post are not in the data.
- The K-Means score picks eight clusters, one of them a single author. The four segment names are
  fixed rules on top of those clusters.
- One community only. The thresholds were not tuned or tested on another site.

## What I learned

- A percentage change on tiny counts is not a finding. Correcting for the number of terms tested
  removed every trend I had been reporting.
- My "weekly" windows ended at midnight at the start of the last day, so each one silently missed
  a day. A test that counts the hours in a window catches this.
- Checking that a model's numbers are real is not enough. One draft passed that check and still
  said "only 3 out of 485 posts were answered", when 3 was the number of posts that week. I
  stopped asking the model for figures.
- A silhouette score that leaves out the noise points cannot be compared with one that keeps
  them.
- The same data gave other topics on Linux than on my Mac. scikit-learn's `max_features` breaks
  ties by sort order, which depends on the CPU, so the vocabulary differed before any model ran.
- Running the same pipeline on two databases and comparing the files showed differences that
  equal row counts had hidden.

## Data licence

The questions and answers in `data/` are by Cross Validated contributors under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Each row has its author's name,
and each question its link.
