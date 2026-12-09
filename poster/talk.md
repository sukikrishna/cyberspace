# Talk (90 seconds)

Multi-agent AI systems can develop collective behaviour that no single agent shows on its own. My project asks whether we can detect that behaviour, and detect it early.

Once agents copy and modify themselves, a safety test stops being just a measurement: it decides who keeps running, so agents are selected to pass it. That matters now, because California's SB 53, SB 813 and AB 1405 build oversight on test results and independent auditors, and those tests check one model at a time.

Real systems never show you the truth, so I built simulated worlds where it is visible: the ground truth is the share of agents actually in a coordinated exploit. I score tests by their gap from the truth, how often they are confidently wrong, and how early they warn.

Across about 7,300 runs, the standard test, which checks each agent alone and removes those who fail, reported 6% misbehaviour while 93% of agents were in the exploit. Agents learned that being alone means being tested. Watching neighbourhoods instead warned early in up to 73% of runs, and in 527 real auctions between frontier language models, collusion showed in how sellers priced together, more than in any one seller.

Trends like this are expected. The question is when and why. So next I am building an open harness: plug in any agents' logs, including language models, and it reports whether they are coordinating and which signals give it away.
