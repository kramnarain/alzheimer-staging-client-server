"""
On-screen mirror of the two alert stations.

The logic matches the Arduino sketches in firmware/, so the panels in the
browser show what the hardware would show.
"""


def mcu_state(stage, conf_pct):
    """stage in {CN, MCI, AD, UNK}; conf_pct is an integer from 0 to 100."""
    s = (stage or "UNK").upper()
    confidence = f"Confidence: {conf_pct}%"
    if s == "CN":
        local = {"led": "green", "buzzer": "chirp",
                 "lcd": ["CN  Normal", confidence]}
        remote = {"led": "green", "alert": False, "buzzer": "off",
                  "lcd": ["Reading: CN", confidence]}
    elif s == "MCI":
        local = {"led": "amber", "buzzer": "double beep",
                 "lcd": ["MCI  Early", confidence]}
        remote = {"led": "red", "alert": True, "buzzer": "repeating",
                  "lcd": ["** ALERT: MCI **", confidence]}
    elif s == "AD":
        local = {"led": "red", "buzzer": "long tone",
                 "lcd": ["AD  Alzheimer's", confidence]}
        remote = {"led": "red", "alert": True, "buzzer": "repeating",
                  "lcd": ["** ALERT: AD **", confidence]}
    else:
        local = {"led": "off", "buzzer": "off",
                 "lcd": ["Uncertain", "check input"]}
        remote = {"led": "off", "alert": False, "buzzer": "off",
                  "lcd": ["Uncertain", "not classified"]}
    return {"mega1": local, "mega2": remote}
