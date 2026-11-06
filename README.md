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

## Files

All data files are in [`hetrec2011-lastfm-2k/`](hetrec2011-lastfm-2k/). They are
tab-separated and include a header row.

| File | Contents |
| --- | --- |
| `artists.dat` | Artist IDs, names, Last.fm URLs, and image URLs |
| `tags.dat` | Tag IDs and tag values |
| `user_artists.dat` | User–artist pairs and listening counts (`weight`) |
| `user_friends.dat` | User friendship pairs |
| `user_taggedartists.dat` | User–artist–tag assignments with calendar dates |
| `user_taggedartists-timestamps.dat` | The same tag assignments with Unix timestamps in milliseconds |
| `readme.txt` | Original dataset documentation, license, and citation details |

The main identifiers connect the files:

- `artistID` maps to `id` in `artists.dat`.
- `tagID` maps to `tagID` in `tags.dat`.
- `userID` identifies users consistently across the interaction, friendship,
  and tagging files.

## Loading the data

For example, the listening data can be loaded with pandas:

```python
import pandas as pd

user_artists = pd.read_csv(
    "hetrec2011-lastfm-2k/user_artists.dat",
    sep="\t",
)

print(user_artists.head())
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
