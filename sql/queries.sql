-- Requêtes d'exploitation de la base (tables créées par scripts/load_db.py).
-- Écrites pour PostgreSQL, elles passent aussi sur SQLite sauf mention contraire.
-- Tables : matches, features, upcoming_matches, goalscorers, shootouts.


-- 1. Classement des équipes par nombre de victoires (toutes compétitions)
WITH team_results AS (
    SELECT home_team AS team, result = 'H' AS win, result = 'D' AS draw FROM matches
    UNION ALL
    SELECT away_team AS team, result = 'A' AS win, result = 'D' AS draw FROM matches
)
SELECT team,
       COUNT(*)                                             AS matches,
       SUM(CASE WHEN win THEN 1 ELSE 0 END)                 AS wins,
       SUM(CASE WHEN draw THEN 1 ELSE 0 END)                AS draws,
       ROUND(100.0 * SUM(CASE WHEN win THEN 1 ELSE 0 END) / COUNT(*), 1) AS win_pct
FROM team_results
GROUP BY team
ORDER BY wins DESC
LIMIT 20;


-- 2. Buts moyens par compétition (au moins 100 matchs pour éviter les petits échantillons)
SELECT tournament,
       COUNT(*)                         AS matches,
       ROUND(AVG(total_goals) * 1.0, 2) AS avg_goals,
       MAX(total_goals)                 AS max_goals
FROM matches
GROUP BY tournament
HAVING COUNT(*) >= 100
ORDER BY avg_goals DESC;


-- 3. Bilan complet d'une équipe (ici le Maroc), par type de terrain
SELECT CASE
           WHEN neutral THEN 'neutre'
           WHEN home_team = 'Morocco' THEN 'domicile'
           ELSE 'extérieur'
       END                                                         AS venue,
       COUNT(*)                                                    AS matches,
       SUM(CASE WHEN (home_team = 'Morocco' AND result = 'H')
                  OR (away_team = 'Morocco' AND result = 'A') THEN 1 ELSE 0 END) AS wins,
       SUM(CASE WHEN result = 'D' THEN 1 ELSE 0 END)               AS draws,
       SUM(CASE WHEN (home_team = 'Morocco' AND result = 'A')
                  OR (away_team = 'Morocco' AND result = 'H') THEN 1 ELSE 0 END) AS losses,
       SUM(CASE WHEN home_team = 'Morocco' THEN home_score ELSE away_score END) AS goals_for,
       SUM(CASE WHEN home_team = 'Morocco' THEN away_score ELSE home_score END) AS goals_against
FROM matches
WHERE 'Morocco' IN (home_team, away_team)
GROUP BY 1
ORDER BY matches DESC;


-- 4. Confrontations directes entre deux équipes, vues depuis la première
SELECT date,
       tournament,
       CASE WHEN home_team = 'France' THEN home_score ELSE away_score END AS france_goals,
       CASE WHEN home_team = 'France' THEN away_score ELSE home_score END AS opponent_goals,
       CASE
           WHEN result = 'D' THEN 'nul'
           WHEN (home_team = 'France') = (result = 'H') THEN 'victoire France'
           ELSE 'défaite France'
       END AS outcome
FROM matches
WHERE (home_team = 'France' AND away_team = 'Morocco')
   OR (home_team = 'Morocco' AND away_team = 'France')
ORDER BY date DESC;


-- 5. Résultats domicile / nul / extérieur selon que le terrain est neutre ou non
SELECT neutral,
       COUNT(*) AS matches,
       ROUND(100.0 * SUM(CASE WHEN result = 'H' THEN 1 ELSE 0 END) / COUNT(*), 1) AS home_win_pct,
       ROUND(100.0 * SUM(CASE WHEN result = 'D' THEN 1 ELSE 0 END) / COUNT(*), 1) AS draw_pct,
       ROUND(100.0 * SUM(CASE WHEN result = 'A' THEN 1 ELSE 0 END) / COUNT(*), 1) AS away_win_pct
FROM matches
GROUP BY neutral;


-- 6. Buts moyens par décennie (PostgreSQL uniquement, sur SQLite remplacer EXTRACT par CAST(strftime('%Y', date) AS INTEGER))
SELECT (EXTRACT(YEAR FROM date)::int / 10) * 10 AS decade,
       COUNT(*)                                 AS matches,
       ROUND(AVG(total_goals)::numeric, 2)      AS avg_goals
FROM matches
GROUP BY 1
ORDER BY 1;


-- 7. Meilleurs buteurs en sélection (hors buts contre son camp)
SELECT scorer, team, COUNT(*) AS goals,
       SUM(CASE WHEN penalty THEN 1 ELSE 0 END) AS penalties
FROM goalscorers
WHERE NOT own_goal
GROUP BY scorer, team
ORDER BY goals DESC
LIMIT 15;


-- 8. Les 10 équipes les mieux classées en Elo à la date de leur dernier match
WITH last_elo AS (
    SELECT home_team AS team, date, home_elo AS elo FROM features
    UNION ALL
    SELECT away_team AS team, date, away_elo AS elo FROM features
),
ranked AS (
    SELECT team, date, elo, ROW_NUMBER() OVER (PARTITION BY team ORDER BY date DESC) AS rn
    FROM last_elo
)
SELECT team, date AS last_match, ROUND(CAST(elo AS numeric), 0) AS elo_before_last_match
FROM ranked
WHERE rn = 1 AND date >= '2024-01-01'
ORDER BY elo DESC
LIMIT 10;
