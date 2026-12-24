-- PostgreSQL views for the measures in exports/powerbi_measures.md.
-- v_content_gap_backlog uses the same formula as reports/content_gaps.csv.
CREATE OR REPLACE VIEW v_monthly_active_authors AS
SELECT
    DATE_TRUNC('month', created_at)::date AS month,
    COUNT(DISTINCT author_id) AS monthly_active_authors
FROM posts
GROUP BY 1;

CREATE OR REPLACE VIEW v_answer_rate AS
SELECT
    DATE_TRUNC('month', created_at)::date AS month,
    AVG(CASE WHEN is_answered THEN 1.0 ELSE 0.0 END) AS answer_rate
FROM posts
GROUP BY 1;

CREATE OR REPLACE VIEW v_topic_wow_growth AS
WITH weekly AS (
    SELECT
        t.name AS topic,
        DATE_TRUNC('week', p.created_at)::date AS week,
        COUNT(*) AS posts
    FROM posts AS p
    JOIN post_tags AS pt ON pt.post_id = p.id
    JOIN tags AS t ON t.id = pt.tag_id
    GROUP BY 1, 2
),
comparison AS (
    -- Join on the date, because a topic has no row for a week without posts.
    SELECT
        w.topic,
        w.week,
        w.posts,
        COALESCE(p.posts, 0) AS prior_posts
    FROM weekly AS w
    LEFT JOIN weekly AS p ON p.topic = w.topic AND p.week = w.week - 7
)
SELECT
    topic,
    week,
    posts,
    prior_posts,
    -- NULL means the topic is new that week: there is no base for a percentage.
    (posts - prior_posts)::numeric / NULLIF(prior_posts, 0) AS wow_growth
FROM comparison;

CREATE OR REPLACE VIEW v_content_gap_backlog AS
WITH tag_stats AS (
    SELECT
        t.name AS topic,
        COUNT(*) AS posts,
        AVG(CASE WHEN p.is_answered THEN 1.0 ELSE 0.0 END) AS answer_rate,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY p.view_count) AS median_views
    FROM posts AS p
    JOIN post_tags AS pt ON pt.post_id = p.id
    JOIN tags AS t ON t.id = pt.tag_id
    GROUP BY 1
    HAVING COUNT(*) >= 10
),
scored AS (
    SELECT
        *,
        (
            RANK() OVER (ORDER BY posts)
            + (COUNT(*) OVER (PARTITION BY posts) - 1) / 2.0
            + RANK() OVER (ORDER BY median_views)
            + (COUNT(*) OVER (PARTITION BY median_views) - 1) / 2.0
        ) / (2.0 * COUNT(*) OVER ()) AS demand_percentile
    FROM tag_stats
)
SELECT
    topic,
    posts,
    answer_rate,
    median_views,
    demand_percentile * (1 - answer_rate) AS gap_score
FROM scored;
