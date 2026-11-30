E1 (callback acknowledged; earlier vague "I'll call you" is replaced)
  Customer: I'll consult with my mother once. ... So I'll call you on this number.
  Agent: ... you can discuss with your family. I'll take a follow-up from you by tomorrow evening. You can decide comfortably by then, okay?
  Customer: Okay, ma'am, okay.
  -> callback status "agreed", options [{"day_kind":"tomorrow","period":"evening"}]; blockers primary "family_discussion"; appointment confirmed false.

E2 (agent callback statement never acknowledged)
  Agent: If you are planning for Friday, then we will take a follow-up call from you on Wednesday for time confirmation.
  Agent: Okay. Could you please tell me the patient's good name?
  -> callback status "unacknowledged" (the customer never answered the callback proposal); a Friday visit plan is not a callback and not a vague postponement.

E3 (accepted two-date window)
  Customer: Do one thing, call me on the 4th or 5th. Until then, I am out of Varuna City.
  Agent: Fine, no problem, I will call you at that time.
  -> callback "agreed", options [{"day_kind":"date","day_of_month":4,"month":11}, {"day_kind":"date","day_of_month":5,"month":11}] (November was said earlier); blockers primary "travel_constraint".

E4 (final refusal of an existing booking)
  Customer: Okay thank you, no, I'll cancel the appointment, thank you.
  -> refusal final_refusal true.

E5 (hedged but booked slot is still confirmed)
  Customer: Don't confirm it. I can come before or after that as well. ... But for now, keep the appointment for 2 o'clock, I'll come.
  Agent: Okay, whatever the update is, please let me know.
  -> appointment confirmed true, when {"day_kind":"tomorrow","hour":2}.

E6 (money blocker plus specific agent callback)
  Customer: Sir, for now, say tomorrow or the day after, when the money comes in.
  Agent: ... I'll call you the day after tomorrow. Okay?
  Customer: Yes, okay, sir.
  -> blockers primary "cost"; callback "agreed", options [{"day_kind":"day_after_tomorrow"}].

E7 (interval callback)
  Agent: You send me the report, I will tell you in 15 minutes what needs to be done ... I will confirm it to you, okay?
  Customer: Okay, okay.
  -> callback "agreed", options [{"day_kind":"in_n_minutes","n":15}].

E8 (accompaniment problem is travel, not family discussion)
  Customer: It's not confirmed yet because my husband is away. Once he's back, I'll tell you because I can't come alone as I have a lot of pain.
  -> blockers primary "travel_constraint"; vague_postponement true ("once he's back, I'll let you know"); callback "none".

E9 (bare "next week" accepted)
  Agent: Okay, so when should I call you? Should I call next week?
  Customer: Yes, call in between, if my younger brother or elder brother are free then I'll come with them.
  -> callback "agreed", options [{"day_kind":"next_week"}].

E10 (long deferral while in other treatment)
  Customer: I am not coming now, maybe it will take another month or two. Actually my treatment is going on from WellSpring Living.
  -> blockers primary "current_treatment"; readiness consult_deferred_over_30_days true; vague_postponement true.

E11 (number replacement is not do-not-contact)
  Customer: This isn't my number, it's my wife's. ... Please note down my number and remove this one. My number is ...
  -> refusal do_not_contact false; invalid wrong_contact false.

E12 (need unclear, customer disengages)
  Customer: It's not exactly for pain, actually, there's stiffness in the body. ... Only when you tell me will I want it. You're not telling me. Forget it.
  -> meaningful_conversation true; invalid no_pain_need false; refusal final_refusal false; blockers primary "treatment_concern"; readiness need_or_willingness_unclear true.
