F26_MATH168
# F26 MATH 168 — Last.fm Dataset

This repository contains the **HetRec 2011 Last.fm 2K dataset**, a collection of
music-listening, tagging, and social-network data from Last.fm. It can be used
to study recommender systems, user–item networks, social graphs, and tagging
behavior.

## Dataset summary

- 1,892 users
- 17,632 artists
- 92,834 user–artist listening relationships
- 12,717 bidirectional friendship relationships
- 11,946 tags
- 186,479 user–tag–artist assignments

The dataset was released for the 2nd International Workshop on Information
Heterogeneity and Fusion in Recommender Systems (HetRec 2011), held at ACM
RecSys 2011.

## Research task: friendship–taste similarity

The repository contains two reproducible friendship analyses:

- [Matched-pair homophily](friendship_homophily/README.md) compares taste
  similarity for friends and degree- and activity-matched non-friends.
- [Taste-community alignment](friendship_community_comparison/README.md) tests
  how friendships are distributed across the three listening-based communities.

This project tests **music-taste homophily**: whether users connected in the
Last.fm friendship network have more similar listening preferences than users
who are not connected. First, aggregate the tag assignments into an
artist–tag profile, where each artist is represented by the user-generated
descriptors applied to it. Then represent each user by the weighted combination
of the tag profiles of the artists they listen to, using `weight` from
`user_artists.dat` (optionally transformed as `log(1 + weight)` so extremely
large play counts do not dominate). Formally, if `W` is the user–artist
listening matrix and `T` is the artist–tag matrix, the user taste matrix is
`X = WT`. After normalizing the rows of `X`, compare cosine similarity for
friend pairs in `user_friends.dat` against matched non-friend pairs or a
degree-preserving randomized network. Significantly higher similarity among
friends would support friendship–taste homophily, although it would show an
association rather than whether friendship caused shared taste. This task is
inspired by [Duricic et al. (2021)](https://doi.org/10.1145/3487351.3492706),
who studied Last.fm friendship homophily using artist profiles and preferences
for mainstream, novel, and diverse music; here, tags provide a more semantic
description of listening taste.

## Dataset structure and mappings

All data files are in [`hetrec2011-lastfm-2k/`](hetrec2011-lastfm-2k/). The
`.dat` files are tab-separated and include a header row. The dataset has two
lookup tables (`artists.dat` and `tags.dat`) and four relationship tables.
There is no separate user table: users are represented by anonymous integer
IDs that recur across the relationship files.

At a high level, the files describe three kinds of connections:

```text
userID ──listens to──> artistID
userID ──friends with──> friendID (another userID)
userID ──assigns──> tagID ──to──> artistID
```

### `artists.dat` — artist lookup table

One row identifies one artist.

| Column | Meaning |
| --- | --- |
| `id` | Unique artist identifier; referenced as `artistID` in other files |
| `name` | Artist name |
| `url` | Artist's Last.fm page |
| `pictureURL` | URL of the artist image available when the data was collected |

For example, artist ID `51` maps to **Duran Duran**, and artist ID `52` maps
to **Morcheeba**. The URLs are historical and may no longer be active.

### `tags.dat` — user-created tag lookup table

One row defines one descriptive tag. A tag is a free-form label that a Last.fm
user attached to an artist. It is **not limited to musical genre**, and it
should not be interpreted as an official or objective classification of the
artist.

| Column | Meaning |
| --- | --- |
| `tagID` | Unique tag identifier; used in both tagged-artist files |
| `tagValue` | Human-readable tag, such as `metal`, `chillout`, or `downtempo` |

Tags can describe many different aspects of an artist, including:

| Tag type | Examples found in this dataset |
| --- | --- |
| Genre or style | `rock`, `electronic`, `chillout` |
| Era | `80s` |
| Mood or listening context | `sad`, `party` |
| Geographic or cultural association | `british` |
| Performer characteristic | `female vocalists`, `singer-songwriter` |
| Instrumentation or sound | `guitar`, `instrumental` |
| Personal reaction or behavior | `favorites`, `awesome`, `seen live` |

For example, `tagID = 13` maps to `chillout`, while `tagID = 127` maps to
`seen live`. The complete set forms a user-generated **folksonomy** rather than
a controlled taxonomy. Tags may therefore be subjective, overlapping, highly
specific, inconsistently formatted, or similar in meaning to other tags.

### `user_artists.dat` — listening relationships

One row represents one user's listening activity for one artist.

| Column | Meaning | Maps to |
| --- | --- | --- |
| `userID` | Anonymous user identifier | The same user namespace used in all user-related files |
| `artistID` | Artist the user listened to | `artists.dat.id` |
| `weight` | Number of times the user listened to that artist | Numeric interaction strength |

Example: `(userID=2, artistID=51, weight=13883)` means user `2` listened to
Duran Duran `13,883` times. This table can be treated as a weighted bipartite
network between users and artists, or as a user–item interaction matrix for a
recommender system.

### `user_friends.dat` — social-network relationships

One row connects two users.

| Column | Meaning | Maps to |
| --- | --- | --- |
| `userID` | Source user | User IDs in the listening and tagging files |
| `friendID` | A friend of the source user | The same ID namespace as `userID` |

The friendships are bidirectional in the dataset. Thus, each undirected
friendship is represented by two directed rows, one in each direction. There
are 25,434 directed rows corresponding to 12,717 unique friendships. For graph
analysis, use both rows for a directed representation or collapse each pair
into one edge for an undirected representation.

### `user_taggedartists.dat` — tag assignments with dates

One row records a user applying a tag to an artist on a calendar date. An
artist can receive many different tags from many users, and a user can assign
multiple tags to the same artist. These assignments capture users' perceptions
and behavior, not just fixed properties of the music.

| Column | Meaning | Maps to |
| --- | --- | --- |
| `userID` | User who assigned the tag | User IDs in the other relationship files |
| `artistID` | Artist that was tagged | `artists.dat.id` |
| `tagID` | Tag that was assigned | `tags.dat.tagID` |
| `day` | Day of assignment | Calendar date component |
| `month` | Month of assignment | Calendar date component |
| `year` | Year of assignment | Calendar date component |

Example: `(userID=2, artistID=52, tagID=13, day=1, month=4, year=2009)`
means user `2` tagged Morcheeba with `chillout` on April 1, 2009.

### `user_taggedartists-timestamps.dat` — tag assignments with timestamps

This file describes the same type of user–artist–tag event as
`user_taggedartists.dat`, but stores the time as one Unix timestamp rather than
three calendar columns.

| Column | Meaning | Maps to |
| --- | --- | --- |
| `userID` | User who assigned the tag | User IDs in the other relationship files |
| `artistID` | Artist that was tagged | `artists.dat.id` |
| `tagID` | Tag that was assigned | `tags.dat.tagID` |
| `timestamp` | Assignment time in Unix milliseconds | Can be converted to a datetime |

Use either tagged-artist file depending on the desired time representation;
they are alternative versions of the same 186,479 assignments.

### `readme.txt` — original documentation

This is the documentation distributed with the dataset. It includes the
original description, statistics, schemas, non-commercial-use terms, credits,
contact information, and recommended citation.

### Cross-file mapping reference

| Identifier | Defined in | Referenced in |
| --- | --- | --- |
| Artist | `artists.dat.id` | `user_artists.dat.artistID` and both tagged-artist files' `artistID` |
| Tag | `tags.dat.tagID` | Both tagged-artist files' `tagID` |
| User | No separate lookup table | `userID` in all four relationship files and `friendID` in `user_friends.dat` |

The listening and tagging tables can be enriched with artist names by joining
`artistID` to `artists.dat.id`. The tagging tables can also be enriched with
tag text by joining `tagID` to `tags.dat.tagID`. To combine listening or
tagging behavior with the social graph, match their `userID` values to either
endpoint in `user_friends.dat`.

## Loading the data

For example, load the listening data and map each `artistID` to its artist
metadata with pandas:

```python
import pandas as pd

data_dir = "hetrec2011-lastfm-2k"

artists = pd.read_csv(f"{data_dir}/artists.dat", sep="\t")
user_artists = pd.read_csv(f"{data_dir}/user_artists.dat", sep="\t")

listening_with_names = user_artists.merge(
    artists,
    left_on="artistID",
    right_on="id",
    how="left",
)

print(listening_with_names[["userID", "artistID", "name", "weight"]].head())
```

## License and citation

The dataset is provided for **non-commercial use**. Personal information such
as user names is not included. See the dataset's
[`readme.txt`](hetrec2011-lastfm-2k/readme.txt) for the full usage terms,
credits, and recommended citation.

When using the data, cite Last.fm and the HetRec 2011 workshop:

> Cantador, I., Brusilovsky, P., & Kuflik, T. (2011). *2nd Workshop on
> Information Heterogeneity and Fusion in Recommender Systems (HetRec 2011).* 
> Proceedings of the 5th ACM Conference on Recommender Systems.
