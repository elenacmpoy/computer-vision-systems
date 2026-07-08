# Recognition methods package.
# Each method module must expose:
#
#   name         : str           — human-readable name
#   extensions   : list[str]     — file extensions it can load (e.g. ['.png','.jpg'])
#   precompute(img_bgr) -> dict  — extract features from a model image, return serialisable dict
#   compare(features_query, features_model) -> float
#                                — similarity score (higher = more similar)
#   display_info(frame, results) — optional: draw extra info on the frame
