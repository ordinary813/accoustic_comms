# stand-in for the Windows-only winsound module, so play.py can be tested without playing audio
SND_MEMORY = 4


def PlaySound(*args, **kwargs):
    pass
