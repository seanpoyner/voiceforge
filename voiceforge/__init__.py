"""VoiceForge: a live, multi-granularity voice-retrieval index over a personal
research-voice corpus.

Sibling to DreamForge (which serves consolidated facts); this serves
prose exemplars ranked by voice/style/diction, for voice-matched rewriting.

Architecture and several patterns (embed client, chunk cleaning, geometric
weighting, hybrid retrieval, FastMCP serving) are adapted with attribution from
Sean Poyner's DreamForge (github.com/seanpoyner/dreamforge).
"""

__version__ = "0.1.0"
