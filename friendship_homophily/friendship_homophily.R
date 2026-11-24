#!/usr/bin/env Rscript

# Friendship-taste homophily analysis for the HetRec 2011 Last.fm dataset.
# Run from the repository root with:
#   Rscript friendship_homophily/friendship_homophily.R

suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
  library(ggplot2)
  library(scales)
})

set.seed(168)

command_args <- commandArgs(trailingOnly = FALSE)
file_argument <- grep("^--file=", command_args, value = TRUE)
if (length(file_argument) != 1L) {
  stop("Run this analysis with Rscript so its project paths can be resolved.")
}
script_path <- normalizePath(sub("^--file=", "", file_argument), mustWork = TRUE)
analysis_dir <- dirname(script_path)
project_root <- dirname(analysis_dir)

data_dir <- file.path(project_root, "hetrec2011-lastfm-2k")
table_dir <- file.path(analysis_dir, "results", "tables")
figure_dir <- file.path(analysis_dir, "results", "figures")
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)

bootstrap_repetitions <- 2000L
permutation_repetitions <- 1000L

message("Loading data...")
user_artists <- fread(file.path(data_dir, "user_artists.dat"))
friends_raw <- fread(file.path(data_dir, "user_friends.dat"))
tagged <- fread(file.path(data_dir, "user_taggedartists.dat"))

# Canonical user and artist indices.
user_ids <- sort(unique(user_artists$userID))
artist_ids <- sort(unique(user_artists$artistID))
user_lookup <- setNames(seq_along(user_ids), user_ids)
artist_lookup <- setNames(seq_along(artist_ids), artist_ids)
n_users <- length(user_ids)
n_artists <- length(artist_ids)

user_artists[, u := unname(user_lookup[as.character(userID)])]
user_artists[, a := unname(artist_lookup[as.character(artistID)])]

# Unique undirected friendship edges.
friends <- unique(friends_raw[, .(
  user1 = pmin(userID, friendID),
  user2 = pmax(userID, friendID)
)][user1 != user2])
friends[, u := unname(user_lookup[as.character(user1)])]
friends[, v := unname(user_lookup[as.character(user2)])]
stopifnot(!anyNA(friends$u), !anyNA(friends$v), nrow(friends) == 12717L)

# User-level matching variables.
degree <- tabulate(c(friends$u, friends$v), nbins = n_users)
user_activity <- user_artists[, .(
  total_plays = sum(weight),
  artists_listened = uniqueN(artistID)
), by = u][order(u)]
stopifnot(identical(user_activity$u, seq_len(n_users)))

# Quantile-based bins with shared values kept in the same bin.
quantile_bin <- function(x, probs = seq(0, 1, length.out = 11L)) {
  breaks <- unique(as.numeric(quantile(x, probs = probs, type = 2)))
  cut(x, breaks = c(-Inf, breaks[-c(1L, length(breaks))], Inf),
      labels = FALSE, include.lowest = TRUE)
}

degree_bin <- quantile_bin(degree)
activity_bin <- quantile_bin(log1p(user_activity$total_plays))
node_stratum <- as.integer(interaction(degree_bin, activity_bin, drop = TRUE))

# Sparse listening matrices. Duplicate user-artist rows, if any, are summed.
W_raw <- sparseMatrix(
  i = user_artists$u,
  j = user_artists$a,
  x = user_artists$weight,
  dims = c(n_users, n_artists)
)
W_log <- sparseMatrix(
  i = user_artists$u,
  j = user_artists$a,
  x = log1p(user_artists$weight),
  dims = c(n_users, n_artists)
)
W_binary <- W_raw
W_binary@x[] <- 1

row_l2_normalize <- function(M) {
  norms <- sqrt(rowSums(M ^ 2))
  norms[norms == 0] <- 1
  Diagonal(x = 1 / norms) %*% M
}

message("Constructing TF-IDF artist-tag and semantic user profiles...")
# One user contributes at most once to an artist-tag cell.
tag_triples <- unique(tagged[, .(userID, artistID, tagID)])
tag_frequency <- tag_triples[, .(artist_frequency = uniqueN(artistID)), by = tagID]
n_tagged_artists <- uniqueN(tag_triples$artistID)
retained_tags <- tag_frequency[
  artist_frequency >= 5L & artist_frequency <= 0.5 * n_tagged_artists,
  tagID
]

artist_tag <- tag_triples[
  tagID %in% retained_tags & artistID %in% artist_ids,
  .(distinct_taggers = uniqueN(userID)),
  by = .(artistID, tagID)
]
retained_tag_ids <- sort(unique(artist_tag$tagID))
tag_lookup <- setNames(seq_along(retained_tag_ids), retained_tag_ids)
artist_tag[, a := unname(artist_lookup[as.character(artistID)])]
artist_tag[, t := unname(tag_lookup[as.character(tagID)])]
tag_df <- artist_tag[, .(df = uniqueN(artistID)), by = t]
artist_tag[tag_df, df := i.df, on = "t"]
artist_tag[, tfidf := log1p(distinct_taggers) *
             log((1 + n_tagged_artists) / (1 + df))]

T_artist <- sparseMatrix(
  i = artist_tag$a,
  j = artist_tag$t,
  x = artist_tag$tfidf,
  dims = c(n_artists, length(retained_tag_ids))
)
T_artist <- row_l2_normalize(T_artist)
X_semantic <- row_l2_normalize(W_log %*% T_artist)

profiles <- list(
  "Tag-semantic (log weights)" = X_semantic,
  "Direct listening (log weights)" = row_l2_normalize(W_log),
  "Direct listening (binary)" = row_l2_normalize(W_binary),
  "Direct listening (raw weights)" = row_l2_normalize(W_raw)
)

# Enumerate non-friend dyads and match within unordered pairs of node strata.
message("Matching each friendship to a degree/activity-stratified non-friend dyad...")
pair_indices <- combn(n_users, 2L)
all_pairs <- data.table(u = pair_indices[1L, ], v = pair_indices[2L, ])
rm(pair_indices)
pair_code <- function(u, v) (u - 1L) * n_users + v
friend_codes <- pair_code(friends$u, friends$v)
all_pairs[, code := pair_code(u, v)]
nonfriends <- all_pairs[!code %in% friend_codes]
rm(all_pairs)

stratum_key <- function(u, v) {
  s1 <- node_stratum[u]
  s2 <- node_stratum[v]
  paste(pmin(s1, s2), pmax(s1, s2), sep = ":")
}
friends[, stratum := stratum_key(u, v)]
nonfriends[, stratum := stratum_key(u, v)]

friend_rows_by_stratum <- split(seq_len(nrow(friends)), friends$stratum)
candidate_rows_by_stratum <- split(seq_len(nrow(nonfriends)), nonfriends$stratum)
matched_parts <- vector("list", length(friend_rows_by_stratum))
replacement_strata <- character(0)
for (k in seq_along(friend_rows_by_stratum)) {
  stratum <- names(friend_rows_by_stratum)[k]
  friend_rows <- friend_rows_by_stratum[[k]]
  candidate_rows <- candidate_rows_by_stratum[[stratum]]
  if (is.null(candidate_rows)) {
    stop("No non-friend candidates are available in matching stratum ", stratum)
  }
  use_replacement <- length(candidate_rows) < length(friend_rows)
  if (use_replacement) replacement_strata <- c(replacement_strata, stratum)
  selected <- sample(candidate_rows, length(friend_rows), replace = use_replacement)
  matched_parts[[k]] <- data.table(
    match_id = friend_rows,
    matched_u = nonfriends$u[selected],
    matched_v = nonfriends$v[selected],
    used_replacement = use_replacement
  )
}
matched <- rbindlist(matched_parts)[order(match_id)]
stopifnot(identical(matched$match_id, seq_len(nrow(friends))))

# Matching diagnostics at the endpoint level.
endpoint_summary <- function(u, sample_name) {
  data.table(
    sample = sample_name,
    log_degree = log1p(degree[u]),
    log_total_plays = log1p(user_activity$total_plays[u]),
    artists_listened = user_activity$artists_listened[u]
  )
}
friend_endpoints <- endpoint_summary(c(friends$u, friends$v), "Friends")
matched_endpoints <- endpoint_summary(c(matched$matched_u, matched$matched_v), "Matched non-friends")
balance_long <- rbind(friend_endpoints, matched_endpoints)
balance <- rbindlist(lapply(
  c("log_degree", "log_total_plays", "artists_listened"),
  function(variable) {
    x <- friend_endpoints[[variable]]
    y <- matched_endpoints[[variable]]
    pooled_sd <- sqrt((var(x) + var(y)) / 2)
    data.table(
      variable = variable,
      friend_mean = mean(x),
      matched_nonfriend_mean = mean(y),
      standardized_mean_difference = (mean(x) - mean(y)) / pooled_sd
    )
  }
))

fwrite(balance, file.path(table_dir, "homophily_matching_balance.csv"))

# Calculate dense user-user similarity once per representation. With 1,892 users,
# each matrix is small enough for repeated node-label permutations.
message("Computing similarities, bootstrap intervals, and permutation tests...")
similarity_matrices <- lapply(profiles, function(X) as.matrix(tcrossprod(X)))

pair_similarity <- function(S, u, v) S[cbind(u, v)]
pair_results <- data.table(
  match_id = seq_len(nrow(friends)),
  friend_user1 = user_ids[friends$u],
  friend_user2 = user_ids[friends$v],
  matched_nonfriend_user1 = user_ids[matched$matched_u],
  matched_nonfriend_user2 = user_ids[matched$matched_v]
)
summary_parts <- vector("list", length(similarity_matrices))

for (p in seq_along(similarity_matrices)) {
  profile_name <- names(similarity_matrices)[p]
  S <- similarity_matrices[[p]]
  friend_similarity <- pair_similarity(S, friends$u, friends$v)
  nonfriend_similarity <- pair_similarity(S, matched$matched_u, matched$matched_v)
  differences <- friend_similarity - nonfriend_similarity

  safe_name <- c("semantic_log", "listening_log", "listening_binary", "listening_raw")[p]
  pair_results[[paste0(safe_name, "_friend")]] <- friend_similarity
  pair_results[[paste0(safe_name, "_matched_nonfriend")]] <- nonfriend_similarity
  pair_results[[paste0(safe_name, "_difference")]] <- differences

  bootstrap_means <- replicate(
    bootstrap_repetitions,
    mean(sample(differences, length(differences), replace = TRUE))
  )
  ci <- quantile(bootstrap_means, c(0.025, 0.975), names = FALSE)

  # Quadratic-assignment-style null: permute taste profiles across user nodes
  # while leaving friend and matched-nonfriend dyads fixed.
  permutation_differences <- numeric(permutation_repetitions)
  for (b in seq_len(permutation_repetitions)) {
    perm <- sample.int(n_users)
    permutation_differences[b] <- mean(
      pair_similarity(S, perm[friends$u], perm[friends$v]) -
        pair_similarity(S, perm[matched$matched_u], perm[matched$matched_v])
    )
  }

  summary_parts[[p]] <- data.table(
    profile = profile_name,
    friend_pairs = nrow(friends),
    matched_nonfriend_pairs = nrow(matched),
    friend_mean = mean(friend_similarity),
    friend_median = median(friend_similarity),
    matched_nonfriend_mean = mean(nonfriend_similarity),
    matched_nonfriend_median = median(nonfriend_similarity),
    mean_difference = mean(differences),
    percent_difference_vs_matched = 100 * mean(differences) / mean(nonfriend_similarity),
    ci_95_lower = ci[1L],
    ci_95_upper = ci[2L],
    paired_standardized_effect = mean(differences) / sd(differences),
    qap_p_one_sided = (1 + sum(permutation_differences >= mean(differences))) /
      (permutation_repetitions + 1),
    qap_p_two_sided = (1 + sum(abs(permutation_differences) >= abs(mean(differences)))) /
      (permutation_repetitions + 1),
    bootstrap_repetitions = bootstrap_repetitions,
    permutation_repetitions = permutation_repetitions
  )
}

homophily_summary <- rbindlist(summary_parts)
fwrite(homophily_summary, file.path(table_dir, "homophily_summary.csv"))
fwrite(pair_results, file.path(table_dir, "homophily_pair_similarities.csv"))

profile_summary <- data.table(
  quantity = c(
    "Users", "Friend pairs", "Matched non-friend pairs",
    "Tagged artists used for IDF", "Retained tags", "Nonzero artist-tag cells",
    "Degree bins", "Activity bins", "Node strata", "Strata requiring replacement"
  ),
  value = c(
    n_users, nrow(friends), nrow(matched), n_tagged_artists,
    length(retained_tag_ids), nrow(artist_tag), length(unique(degree_bin)),
    length(unique(activity_bin)), length(unique(node_stratum)),
    length(replacement_strata)
  )
)
fwrite(profile_summary, file.path(table_dir, "homophily_profile_summary.csv"))

# Forest plot of estimated friend-minus-matched-non-friend differences.
plot_data <- copy(homophily_summary)
plot_data[, profile := factor(profile, levels = rev(names(profiles)))]
effect_plot <- ggplot(plot_data, aes(x = mean_difference, y = profile)) +
  geom_vline(xintercept = 0, color = "grey65", linewidth = 0.5) +
  geom_errorbar(
    aes(xmin = ci_95_lower, xmax = ci_95_upper),
    width = 0.18, linewidth = 0.7, color = "#236B8E", orientation = "y"
  ) +
  geom_point(size = 2.8, color = "#E68613") +
  labs(
    title = "Friends have more similar music tastes than matched non-friends",
    subtitle = "Mean cosine-similarity difference with paired bootstrap 95% intervals",
    x = "Friend similarity - matched non-friend similarity",
    y = NULL,
    caption = "Non-friends are matched on friendship degree and total listening activity."
  ) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.major.y = element_blank(), plot.title.position = "plot")

ggsave(
  file.path(figure_dir, "08_homophily_effects.png"),
  effect_plot, width = 8, height = 4.6, dpi = 300
)

# Primary-measure distribution plot, lightly sampled only for drawing efficiency.
distribution_data <- rbind(
  data.table(group = "Friends", similarity = pair_results$semantic_log_friend),
  data.table(group = "Matched non-friends", similarity = pair_results$semantic_log_matched_nonfriend)
)
distribution_data[, group := factor(group, levels = c("Matched non-friends", "Friends"))]
distribution_plot <- ggplot(distribution_data, aes(x = similarity, fill = group)) +
  geom_density(alpha = 0.45, linewidth = 0.7) +
  geom_vline(
    data = distribution_data[, .(mean_similarity = mean(similarity)), by = group],
    aes(xintercept = mean_similarity, color = group),
    linewidth = 0.8, linetype = "dashed"
  ) +
  scale_fill_manual(values = c("#4C78A8", "#F58518")) +
  scale_color_manual(values = c("#4C78A8", "#F58518"), guide = "none") +
  labs(
    title = "Tag-semantic taste similarity by friendship status",
    subtitle = "Dashed lines mark group means",
    x = "Cosine similarity",
    y = "Density",
    fill = NULL
  ) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "top", plot.title.position = "plot")

ggsave(
  file.path(figure_dir, "09_semantic_similarity_distributions.png"),
  distribution_plot, width = 7.5, height = 4.8, dpi = 300
)

message("Done. Main results:")
print(homophily_summary)
message("Maximum absolute matching SMD: ",
        format(max(abs(balance$standardized_mean_difference)), digits = 3))
