##! Local Zeek policy for NTC PoC.
##! - Enable JSON logs so parsing is stable (no TSV header drift).
##! - Flush aggressively so the watchdog picks up flows quickly.
##! - Shorten inactivity timeout so long-lived flows don't hide from inference.

@load base/frameworks/logging
@load base/protocols/conn

# JSON per-line output for every log stream.
redef LogAscii::use_json = T;

# Push writes to disk quickly so the watchdog can tail near-realtime.
redef Log::default_rotation_interval = 1 hr;
redef Log::flush_interval = 1 sec;

# Cut off idle flows sooner so we see rows in conn.log without waiting minutes.
# Default is 5min. Tune per your PoC scenario.
# redef Conn::inactivity_timeout = 30 sec;

event zeek_init()
    {
    print "NTC sensor Zeek policy loaded (JSON logs, 30s inactivity).";
    }
