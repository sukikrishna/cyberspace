# 90-second talk

Laws like California's SB 53 now treat AI safety test results as public facts. That only works if the tests tell the truth. My project asks: do safety evaluations stay truthful when AI agents copy themselves, modify themselves and interact, and the test decides who keeps running?

In about 7,300 simulated worlds where the hidden truth is visible, a test that checks each agent alone and removes those who fail ends up reporting 6% misbehaviour while 93% of agents are in a coordinated exploit. No agent plans this. Selection teaches them that being alone means being tested. The same test, used only to measure, stays within 7 points of the truth.

Three findings point to fixes. First, enforced tests stay honest if they look like real use: realistic, not exact. Second, relying on the official test alone was confidently wrong 67% of the time; flagging disagreement between independent checks, under 0.1%, as long as one check is not gamed. Third, watch groups, not just individuals. In 527 real auctions where frontier language models formed price cartels on their own, the collusion showed, modestly, in how sellers priced together, and barely in each seller's own prices.

Next, I will run these experiments with language-model agents, test whether agents police each other or learn a code of silence, and release the tools to independent verifiers. The goal is simple: keep people correctly informed.
