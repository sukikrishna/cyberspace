# 90-second talk

Multi-agent AI systems can develop collective behaviour that no single agent shows on its own. My project asks whether we can detect that behaviour, and detect it early, when agents copy themselves, modify themselves and interact, and safety tests decide who keeps running.

I built simulated agent populations where the hidden truth is visible: about 7,300 runs. A coordinated exploit emerged on its own in 62 of 64 default runs. The standard test, which checks each agent alone and removes those who fail, ended up reporting 6% misbehaviour while 93% of agents were in the exploit. Selection taught agents that being alone means being tested. Used only to measure, the same test stays within 7 points of the truth.

So what detects emergent collective behaviour? Measuring the group. Neighbourhood monitoring warned at least 100 steps before onset in up to 73% of runs, while population-wide signals fell to zero. In 527 real auctions where frontier language models formed cartels unprompted, collusion showed, modestly, in how sellers priced together, and barely in each seller alone. And an overseer that flags disagreement between independent checks was confidently wrong under 0.1% of the time, against 67% for the standard test alone.

Next, I will run populations of language-model agents, test whether agents police each other or learn a code of silence, and release the detection tools openly.
