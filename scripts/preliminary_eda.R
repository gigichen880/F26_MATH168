#!/usr/bin/env Rscript

# Reproducible preliminary EDA for the HetRec 2011 Last.fm dataset.
# Run from the repository root with:
#   Rscript scripts/preliminary_eda.R

suppressPackageStartupMessages({
  library(dplyr)
  library(ggplot2)
  library(readr)
  library(scales)
})

set.seed(168)

data_dir <- "hetrec2011-lastfm-2k"
figure_dir <- "results/figures"
table_dir <- "results/tables"
dir.create(figure_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(table_dir, recursive = TRUE, showWarnings = FALSE)

read_dat <- function(filename) {
  read_tsv(
    file.path(data_dir, filename),
    show_col_types = FALSE,
    progress = FALSE,
    locale = locale(encoding = "UTF-8")
  )
}

artists <- read_dat("artists.dat")
tags <- read_dat("tags.dat")
user_artists <- read_dat("user_artists.dat")
friends_raw <- read_dat("user_friends.dat")
tagged <- read_dat("user_taggedartists.dat")

# Canonicalize the bidirectional friendship rows into unique undirected edges.
friends <- friends_raw %>%
  transmute(
    user1 = pmin(userID, friendID),
    user2 = pmax(userID, friendID)
  ) %>%
  filter(user1 != user2) %>%
  distinct()

all_users <- sort(unique(c(
  user_artists$userID,
  friends$user1,
  friends$user2
)))
user_index <- setNames(seq_along(all_users), as.character(all_users))
n_users <- length(all_users)

# Build an adjacency list without requiring a graph package.
adjacency <- vector("list", n_users)
for (i in seq_len(nrow(friends))) {
  u <- unname(user_index[as.character(friends$user1[i])])
  v <- unname(user_index[as.character(friends$user2[i])])
  adjacency[[u]] <- c(adjacency[[u]], v)
  adjacency[[v]] <- c(adjacency[[v]], u)
}

degree <- lengths(adjacency)

# Additional structural statistics for the friendship network.
edge_index_1 <- unname(user_index[as.character(friends$user1)])
edge_index_2 <- unname(user_index[as.character(friends$user2)])
friendship_density <- nrow(friends) / choose(n_users, 2)
degree_assortativity <- cor(
  c(degree[edge_index_1], degree[edge_index_2]),
  c(degree[edge_index_2], degree[edge_index_1])
)

sorted_adjacency <- lapply(adjacency, sort)
triangles_at_node <- integer(n_users)
triangle_count <- 0L

for (i in seq_len(nrow(friends))) {
  u <- edge_index_1[i]
  v <- edge_index_2[i]
  common <- intersect(sorted_adjacency[[u]], sorted_adjacency[[v]])
  common <- common[common > v]

  if (length(common) > 0) {
    triangle_count <- triangle_count + length(common)
    triangles_at_node[u] <- triangles_at_node[u] + length(common)
    triangles_at_node[v] <- triangles_at_node[v] + length(common)
    triangles_at_node[common] <- triangles_at_node[common] + 1L
  }
}

connected_triples <- sum(degree * (degree - 1) / 2)
global_transitivity <- 3 * triangle_count / connected_triples
eligible_clustering <- degree >= 2
local_clustering <- rep(NA_real_, n_users)
local_clustering[eligible_clustering] <-
  triangles_at_node[eligible_clustering] /
  (degree[eligible_clustering] * (degree[eligible_clustering] - 1) / 2)
mean_local_clustering <- mean(local_clustering, na.rm = TRUE)

# Connected components and BFS parent/depth information.
component_id <- integer(n_users)
components <- list()
component_number <- 0L

for (start in seq_len(n_users)) {
  if (component_id[start] != 0L) next

  component_number <- component_number + 1L
  queue <- integer(n_users)
  head <- 1L
  tail <- 1L
  queue[tail] <- start
  component_id[start] <- component_number
  members <- integer(0)

  while (head <= tail) {
    current <- queue[head]
    head <- head + 1L
    members <- c(members, current)

    for (neighbor in adjacency[[current]]) {
      if (component_id[neighbor] == 0L) {
        component_id[neighbor] <- component_number
        tail <- tail + 1L
        queue[tail] <- neighbor
      }
    }
  }

  components[[component_number]] <- members
}

component_sizes <- lengths(components)
component_order <- order(component_sizes, decreasing = TRUE)
component_rank <- integer(length(component_sizes))
component_rank[component_order] <- seq_along(component_order)

user_stats <- tibble(
  userID = all_users,
  degree = degree,
  component_id = component_id,
  component_rank = component_rank[component_id]
)

listening_user_stats <- user_artists %>%
  group_by(userID) %>%
  summarise(
    artists_listened = n_distinct(artistID),
    total_plays = sum(weight),
    median_edge_weight = median(weight),
    .groups = "drop"
  )

artist_stats <- user_artists %>%
  group_by(artistID) %>%
  summarise(
    listeners = n_distinct(userID),
    total_plays = sum(weight),
    median_listener_weight = median(weight),
    .groups = "drop"
  ) %>%
  left_join(artists %>% select(id, name), by = c("artistID" = "id"))

tag_user_stats <- tagged %>%
  group_by(userID) %>%
  summarise(tag_assignments = n(), .groups = "drop")

tag_artist_stats <- tagged %>%
  group_by(artistID) %>%
  summarise(
    tag_assignments = n(),
    distinct_tags = n_distinct(tagID),
    distinct_taggers = n_distinct(userID),
    .groups = "drop"
  )

tag_stats <- tagged %>%
  group_by(tagID) %>%
  summarise(
    assignments = n(),
    artists = n_distinct(artistID),
    users = n_distinct(userID),
    .groups = "drop"
  ) %>%
  left_join(tags, by = "tagID")

full_user_stats <- user_stats %>%
  left_join(listening_user_stats, by = "userID") %>%
  left_join(tag_user_stats, by = "userID")

summary_row <- function(domain, metric, values) {
  tibble(
    domain = domain,
    metric = metric,
    count = length(values),
    minimum = min(values),
    q1 = unname(quantile(values, 0.25)),
    median = median(values),
    mean = mean(values),
    q3 = unname(quantile(values, 0.75)),
    maximum = max(values)
  )
}

descriptive_statistics <- bind_rows(
  summary_row("friendship", "degree", full_user_stats$degree),
  summary_row("listening", "artists per user", full_user_stats$artists_listened),
  summary_row("listening", "total plays per user", full_user_stats$total_plays),
  summary_row("listening", "user-artist edge weight", user_artists$weight),
  summary_row("artist", "listeners per artist", artist_stats$listeners),
  summary_row("artist", "total plays per artist", artist_stats$total_plays),
  summary_row("tagging", "assignments per user", tag_user_stats$tag_assignments),
  summary_row("tagging", "assignments per tagged artist", tag_artist_stats$tag_assignments),
  summary_row("tagging", "distinct tags per tagged artist", tag_artist_stats$distinct_tags)
)

largest_component_size <- max(component_sizes)

dataset_summary <- tibble(
  category = c(
    "Users",
    "Artists in lookup",
    "Tags in lookup",
    "User-artist interactions",
    "Total recorded plays",
    "Directed friendship rows",
    "Unique undirected friendships",
    "Friendship density",
    "Mean friendship degree",
    "Degree assortativity",
    "Friendship triangles",
    "Global transitivity",
    "Mean local clustering (degree >= 2)",
    "Connected components",
    "Users in largest component",
    "Largest-component share",
    "Tag assignments",
    "Users assigning tags",
    "Artists receiving tags",
    "Tags used"
  ),
  value = c(
    n_distinct(user_artists$userID),
    nrow(artists),
    nrow(tags),
    nrow(user_artists),
    sum(user_artists$weight),
    nrow(friends_raw),
    nrow(friends),
    friendship_density,
    mean(degree),
    degree_assortativity,
    triangle_count,
    global_transitivity,
    mean_local_clustering,
    length(component_sizes),
    largest_component_size,
    largest_component_size / n_users,
    nrow(tagged),
    n_distinct(tagged$userID),
    n_distinct(tagged$artistID),
    n_distinct(tagged$tagID)
  )
)

component_table <- tibble(
  component_id = seq_along(component_sizes),
  component_rank = component_rank,
  users = component_sizes
) %>%
  arrange(component_rank)

write_csv(dataset_summary, file.path(table_dir, "dataset_summary.csv"))
write_csv(descriptive_statistics, file.path(table_dir, "descriptive_statistics.csv"))
write_csv(component_table, file.path(table_dir, "component_sizes.csv"))
write_csv(
  full_user_stats %>% arrange(desc(degree), userID) %>% slice_head(n = 20),
  file.path(table_dir, "top_users_by_degree.csv")
)
write_csv(
  artist_stats %>% arrange(desc(listeners), desc(total_plays)) %>% slice_head(n = 20),
  file.path(table_dir, "top_artists_by_listeners.csv")
)
write_csv(
  tag_stats %>% arrange(desc(assignments)) %>% slice_head(n = 20),
  file.path(table_dir, "top_tags_by_assignments.csv")
)

theme_project <- function() {
  theme_minimal(base_size = 12) +
    theme(
      plot.title = element_text(face = "bold", size = 15),
      plot.subtitle = element_text(color = "#4B5563"),
      plot.caption = element_text(color = "#6B7280", hjust = 0),
      panel.grid.minor = element_blank(),
      strip.text = element_text(face = "bold"),
      legend.position = "none"
    )
}

save_plot <- function(plot, filename, width = 8, height = 5.2, dpi = 180) {
  ggsave(
    filename = file.path(figure_dir, filename),
    plot = plot,
    width = width,
    height = height,
    dpi = dpi,
    bg = "white"
  )
}

# 1. Friendship degree distribution.
degree_distribution <- ggplot(full_user_stats, aes(x = degree)) +
  geom_histogram(binwidth = 2, boundary = 0, fill = "#187C8C", color = "white") +
  geom_vline(
    xintercept = median(full_user_stats$degree),
    linetype = "dashed",
    color = "#C4512D",
    linewidth = 0.8
  ) +
  scale_y_continuous(trans = pseudo_log_trans(base = 10), labels = comma) +
  labs(
    title = "Friendship degree distribution",
    subtitle = paste0(
      "Median degree = ", median(full_user_stats$degree),
      "; mean = ", round(mean(full_user_stats$degree), 2),
      "; maximum = ", max(full_user_stats$degree)
    ),
    x = "Number of friends (degree)",
    y = "Number of users (pseudo-log scale)",
    caption = "Dashed line marks the median. Friendship records are collapsed to unique undirected edges."
  ) +
  theme_project()

save_plot(degree_distribution, "01_degree_distribution.png")

# 2. Listening-edge weight distribution.
weight_distribution <- ggplot(user_artists, aes(x = weight)) +
  geom_histogram(bins = 55, fill = "#5B63A6", color = "white") +
  geom_vline(
    xintercept = median(user_artists$weight),
    linetype = "dashed",
    color = "#C4512D",
    linewidth = 0.8
  ) +
  scale_x_log10(labels = comma) +
  scale_y_continuous(labels = comma) +
  labs(
    title = "User-artist listening-weight distribution",
    subtitle = paste0(
      "Median = ", comma(median(user_artists$weight)),
      "; mean = ", comma(round(mean(user_artists$weight))),
      "; maximum = ", comma(max(user_artists$weight))
    ),
    x = "Recorded plays on a user-artist edge (log scale)",
    y = "Number of user-artist edges",
    caption = "The heavy right tail motivates using log(1 + weight) in similarity calculations."
  ) +
  theme_project()

save_plot(weight_distribution, "02_listening_weight_distribution.png")

# 3. Connected-component sizes.
component_plot_data <- component_table %>%
  mutate(component = factor(component_rank, levels = component_rank))

component_plot <- ggplot(component_plot_data, aes(x = component, y = users)) +
  geom_col(fill = ifelse(component_plot_data$component_rank == 1, "#187C8C", "#9CC5CC")) +
  scale_y_continuous(trans = pseudo_log_trans(base = 10), labels = comma) +
  labs(
    title = "Connected components of the friendship network",
    subtitle = paste0(
      length(component_sizes), " components; largest contains ",
      comma(largest_component_size), " users (",
      percent(largest_component_size / n_users, accuracy = 0.1), ")"
    ),
    x = "Component rank by size",
    y = "Number of users (pseudo-log scale)",
    caption = "The first bar is the giant component; remaining components are ordered by size."
  ) +
  theme_project() +
  theme(axis.text.x = element_text(size = 8))

save_plot(component_plot, "03_connected_components.png")

# 4. Component-aware radial layout for the complete friendship network.
# This deterministic overview includes every user and friendship edge.
layout <- tibble(
  node_index = seq_len(n_users),
  userID = all_users,
  x = NA_real_,
  y = NA_real_,
  degree = degree,
  component_rank = component_rank[component_id]
)

largest_component_id <- component_order[1]
giant_nodes <- components[[largest_component_id]]
root <- giant_nodes[which.max(degree[giant_nodes])]

bfs_depth <- rep(NA_integer_, n_users)
bfs_parent <- rep(NA_integer_, n_users)
queue <- integer(length(giant_nodes))
head <- 1L
tail <- 1L
queue[tail] <- root
bfs_depth[root] <- 0L

while (head <= tail) {
  current <- queue[head]
  head <- head + 1L
  neighbors <- adjacency[[current]]
  neighbors <- neighbors[component_id[neighbors] == largest_component_id]
  neighbors <- neighbors[order(degree[neighbors], decreasing = TRUE)]

  for (neighbor in neighbors) {
    if (is.na(bfs_depth[neighbor])) {
      bfs_depth[neighbor] <- bfs_depth[current] + 1L
      bfs_parent[neighbor] <- current
      tail <- tail + 1L
      queue[tail] <- neighbor
    }
  }
}

max_depth <- max(bfs_depth[giant_nodes], na.rm = TRUE)
layout$x[root] <- 0
layout$y[root] <- 0
parent_angle <- rep(0, n_users)

for (depth_value in seq_len(max_depth)) {
  shell <- giant_nodes[bfs_depth[giant_nodes] == depth_value]
  parent_values <- bfs_parent[shell]
  order_key <- parent_angle[parent_values]
  shell <- shell[order(order_key, -degree[shell], all_users[shell])]
  angles <- seq(0, 2 * pi, length.out = length(shell) + 1L)[-1L]
  radius <- 0.78 * sqrt(depth_value / max_depth)
  layout$x[shell] <- radius * cos(angles)
  layout$y[shell] <- radius * sin(angles)
  parent_angle[shell] <- angles
}

small_component_ids <- component_order[-1]
if (length(small_component_ids) > 0) {
  center_angles <- seq(0, 2 * pi, length.out = length(small_component_ids) + 1L)[-1L]

  for (j in seq_along(small_component_ids)) {
    cid <- small_component_ids[j]
    members <- components[[cid]]
    center_x <- 1.03 * cos(center_angles[j])
    center_y <- 1.03 * sin(center_angles[j])
    local_radius <- 0.018 + 0.008 * sqrt(length(members))
    local_angles <- seq(0, 2 * pi, length.out = length(members) + 1L)[-1L]
    layout$x[members] <- center_x + local_radius * cos(local_angles)
    layout$y[members] <- center_y + local_radius * sin(local_angles)
  }
}

edge_plot_data <- friends %>%
  mutate(
    index1 = unname(user_index[as.character(user1)]),
    index2 = unname(user_index[as.character(user2)]),
    x = layout$x[index1],
    y = layout$y[index1],
    xend = layout$x[index2],
    yend = layout$y[index2],
    in_giant = layout$component_rank[index1] == 1
  )

network_plot <- ggplot() +
  geom_segment(
    data = edge_plot_data,
    aes(x = x, y = y, xend = xend, yend = yend, alpha = in_giant),
    color = "#60727A",
    linewidth = 0.12,
    show.legend = FALSE
  ) +
  scale_alpha_manual(values = c(`TRUE` = 0.055, `FALSE` = 0.22)) +
  geom_point(
    data = layout,
    aes(x = x, y = y, size = pmax(degree, 1), color = component_rank == 1),
    alpha = 0.88,
    show.legend = FALSE
  ) +
  scale_size_continuous(range = c(0.25, 3.1), trans = "sqrt") +
  scale_color_manual(values = c(`TRUE` = "#167D8D", `FALSE` = "#D88445")) +
  coord_equal(xlim = c(-1.15, 1.15), ylim = c(-1.15, 1.15), clip = "off") +
  labs(
    title = "Complete Last.fm friendship network",
    subtitle = paste0(
      comma(n_users), " users and ", comma(nrow(friends)),
      " unique undirected friendships"
    ),
    caption = paste0(
      "Teal nodes belong to the giant component; orange nodes belong to the other ",
      length(component_sizes) - 1, " components.\n",
      "Node size represents friendship degree.\n",
      "The deterministic radial layout is intended as a structural overview, not a geographic map."
    )
  ) +
  theme_void(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 15),
    plot.subtitle = element_text(color = "#4B5563"),
    plot.caption = element_text(color = "#6B7280", hjust = 0),
    plot.margin = margin(15, 20, 15, 20)
  )

save_plot(network_plot, "04_whole_friendship_network.png", width = 8, height = 8)

# 5. Additional user-activity distributions.
user_artist_count_plot <- ggplot(full_user_stats, aes(x = artists_listened)) +
  geom_histogram(binwidth = 1, boundary = 0, fill = "#187C8C", color = "white") +
  scale_x_continuous(breaks = c(1, 10, 20, 30, 40, 50)) +
  scale_y_continuous(trans = pseudo_log_trans(base = 10), labels = comma) +
  labs(
    title = "Number of recorded artists per user",
    subtitle = paste0(
      "Median = ", median(full_user_stats$artists_listened),
      "; mean = ", round(mean(full_user_stats$artists_listened), 2)
    ),
    x = "Distinct artists",
    y = "Number of users (pseudo-log scale)",
    caption = "The dataset records at most 50 top artists for most users."
  ) +
  theme_project()

save_plot(user_artist_count_plot, "05a_artists_per_user.png")

user_total_plays_plot <- ggplot(full_user_stats, aes(x = total_plays)) +
  geom_histogram(bins = 45, fill = "#187C8C", color = "white") +
  geom_vline(
    xintercept = median(full_user_stats$total_plays),
    linetype = "dashed",
    color = "#C4512D",
    linewidth = 0.8
  ) +
  scale_x_log10(
    labels = comma,
    breaks = c(10, 100, 1000, 10000, 100000)
  ) +
  scale_y_continuous(labels = comma) +
  labs(
    title = "Total listening activity per user",
    subtitle = paste0(
      "Median = ", comma(median(full_user_stats$total_plays)),
      "; mean = ", comma(round(mean(full_user_stats$total_plays))),
      "; maximum = ", comma(max(full_user_stats$total_plays))
    ),
    x = "Total recorded plays (log scale)",
    y = "Number of users",
    caption = "Dashed line marks the median. Listening intensity varies widely across users."
  ) +
  theme_project()

save_plot(user_total_plays_plot, "05b_total_plays_per_user.png")

# 6. Additional artist-popularity distribution.
artist_popularity_plot <- ggplot(artist_stats, aes(x = listeners)) +
  geom_histogram(bins = 50, fill = "#D88445", color = "white") +
  geom_vline(
    xintercept = median(artist_stats$listeners),
    linetype = "dashed",
    color = "#187C8C",
    linewidth = 0.8
  ) +
  scale_x_log10(labels = comma) +
  scale_y_continuous(trans = pseudo_log_trans(base = 10), labels = comma) +
  labs(
    title = "Artist popularity by number of listeners",
    subtitle = paste0(
      "Median = ", median(artist_stats$listeners),
      " listener; maximum = ", comma(max(artist_stats$listeners)), " listeners"
    ),
    x = "Distinct listeners per artist (log scale)",
    y = "Number of artists (pseudo-log scale)",
    caption = "Most artists have very few observed listeners, producing a strong popularity long tail."
  ) +
  theme_project()

save_plot(artist_popularity_plot, "06_artist_popularity.png")

# 7. Additional tagging-activity distributions.
tag_activity_long <- bind_rows(
  tibble(metric = "Tag assignments per user", value = tag_user_stats$tag_assignments),
  tibble(metric = "Tag assignments per artist", value = tag_artist_stats$tag_assignments)
)

tag_activity_plot <- ggplot(tag_activity_long, aes(x = value)) +
  geom_histogram(bins = 45, fill = "#5B63A6", color = "white") +
  scale_x_log10(labels = comma) +
  scale_y_continuous(trans = pseudo_log_trans(base = 10), labels = comma) +
  facet_wrap(~metric, scales = "free") +
  labs(
    title = "Tagging activity is highly concentrated",
    x = "Number of assignments (log scale)",
    y = "Count (pseudo-log scale)",
    caption = "The long tails motivate frequency filtering and TF-IDF weighting for artist-tag profiles."
  ) +
  theme_project()

save_plot(tag_activity_plot, "07_tagging_activity.png", width = 9, height = 4.8)

cat("Preliminary EDA complete.\n")
cat("Figures:", normalizePath(figure_dir), "\n")
cat("Tables:", normalizePath(table_dir), "\n")
