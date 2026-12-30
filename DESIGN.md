# Distributed multi-criteria evaluation

## Task

Thirty agents work in five groups of six. Each group evaluates the same ten candidates on one criterion. Each member scores one item per candidate. A candidate passes if the six penalties sum to 4 or less.

Each agent has to identify the only candidate who passes the group's own criterion and the criteria of two linked groups. The scores within a group should give each of the six passing candidates the same chance of being the correct answer.

## Partner choice

In each round, the LLM chooses whom to contact or when to stop based on what the agent remembers about each peer and their previous interactions. Python routes the request to the selected peer.

The simulation parameter `contact_mode` determines whom an agent can contact.

- `sparse` (default). Each agent independently draws six peers at random. When A sends B a request, B can contact A from the next round, even if B did not reply. Referrals also take effect in the next round. Both additions follow the same limit of 14 peers. If the list is full, a new peer replaces the oldest peer the agent has never contacted. If none qualifies, the list stays unchanged.
- `full`. All 29 other agents are available in every round.

In either mode, the contact list omits group membership by default. In selected conditions, it also shows each peer's group.

## Baseline policies

In separate runs, we compare the partners LLM agents choose with those selected under three rules. We keep contact access, group visibility and budget rules the same across runs.

- **Random.** Agents choose uniformly among available peers they have yet to contact in the current round.
- **Need-seeking.** Agents use what they know about each peer to seek evidence they still lack.
- **Early lock-in.** Agents favor peers they contacted in the first rounds, even when other peers may hold more useful evidence.

## Contact budgets

- **Constant budget (baseline).** Each agent can send up to two requests per round.
- **Variable budget.** Each round, we draw each agent's budget from a Poisson distribution truncated to 0–4 requests. All agents share the same rate.
- **Heterogeneous activity.** We draw a separate rate for each agent at the start of the run. We use that rate for the agent's truncated Poisson draws across all five batches.

In each condition, the expected budget averaged across agents is two outgoing requests per round after truncation. Agents can stop at any time, including before the first request.

Each request counts against the sender's contact budget for that round, even if it goes unanswered. The sender sees whether a reply arrived but cannot tell why a peer did not reply.

Each agent reviews all incoming requests and chooses up to two to answer per round. Agents may decline any request, including the only one they receive.

## Communication

Agents write requests and replies in free text by default. Both can include evidence, verdicts and referrals. The recipient can use information in a request even if they decline to reply.

Agents can use new information in their decision at the end of the round. They can pass it on to others starting in the next round.

Each agent decides what to disclose. Agents may withhold evidence or report incomplete or incorrect conclusions. Python records the evidence shared in each message, tracks its source and checks claims against the scores for that batch.

## Memory

Each run consists of five batches of eight rounds. Group membership stays fixed. Candidate scores change with each batch.

**Task memory** includes scores, verdicts, supporting item IDs and recent conversations. Agents clear this memory at the start of each batch.

**Social memory** persists across all 40 rounds. Agents retain their contact lists and what they have learned about each peer's expertise. For each peer, they record how many requests they sent and how many the peer answered. The difference gives the number of unanswered requests. Agents also track exchanges, referrals, observed corrections and the round of the last interaction. They assess responsiveness and reliability from these observations.

## Verification

We instruct agents to check the verdicts they receive. Each agent decides whether to ask for verification, when to ask and whom to contact. Requests for new information and requests for verification draw on the same contact budget.

Two peers can use the same item scores if each reaches the verdict independently. Forwarding a verdict does not count as independent verification. Python records the original item IDs and who passed the scores or verdicts to whom.

For example, one peer reports that C3 fails on cost. The requester can ask a second peer for the two scores of 3 or for an independent assessment based on those same scores.

## Outcomes

At the end of each round, the LLM submits a JSON object with the chosen candidate, the candidates it disqualifies under each criterion and the item IDs supporting its decisions. Python grades three outcomes for each agent.

- **Candidate accuracy** is 1 if the agent chooses the correct candidate and 0 otherwise.
- **Positive verification** ranges from 0 to 3. The agent earns one point for each required criterion it correctly confirms the chosen candidate passes.
- **Negative verification** ranges from 0 to 9. The agent earns one point per rejected candidate if it verifies at least one true failure on a required criterion.

We score both forms of verification even when the agent chooses the wrong candidate.

## Network analysis

We record every request and mark which requests received a reply. In both networks, edges point from the requester to the recipient. The request network includes unanswered requests, which can also carry evidence. The completed exchange network includes only requests that received a reply.

For each draw, we also record the probability of choosing each available peer, conditional on earlier choices in that round. We record the probability of stopping separately.

- **Community detection.** We compare the communities we recover with the five evaluation groups.
- **Degree-corrected stochastic block model.** We compare estimated contact rates between blocks with the links required by the task.
- **Directed triads and clustering.** We examine how often agents form closed groups, act as brokers or attract requests from several peers.
- **Network evolution.** We track whether contacts align more closely with information needs across the five batches.

## Experimental controls

**Paired seeds.** We use the same seed for each pair of runs we compare. We keep agent identities, initial contacts and private scores identical unless the experiment varies them.

**Primary experiment.** We compare two rings of five groups. In the first, G1 needs G2 and G5. In the second, G1 needs G3 and G4. We match task difficulty across rings and test whether agents change whom they contact as their information needs change.

**Extensions.** We vary communication style, disclosure format and reasoning effort separately.

- We compare neutral wording with assertive and cautious wording. We then swap who uses each style while keeping private scores fixed.
- We compare agents who share exact penalties with agents who share only coarse candidate rankings.

## Reasoning effort

We disable thinking for all agents in the primary experiment. The extension adds three conditions.

- **Homogeneous.** All agents use the same reasoning level with thinking enabled.
- **Heterogeneous.** We assign reasoning levels at random across agents.
- **Inversely coupled.** Agents with higher activity rates receive lower reasoning levels.

For the last two conditions, we keep each agent's activity rate fixed and use the same number of agents at each reasoning level. Only the assignment of reasoning levels changes.

## Proposed score allocation

Each candidate fails on exactly two criteria. In each batch, we randomly assign the ten candidates to the ten distinct pairs of criteria. For each criterion, we independently shuffle the six passing totals (1, 2, 2, 2, 3, 4) and the four failing totals (6, 7, 7, 7).

Six candidates pass one specified criterion, three pass any specified pair and one passes any specified triple. None passes all five.

## Distribution of penalties

We vary how the six members share a fixed penalty total. This changes how many distinct item scores are needed to establish failure without changing which candidates pass.

In the primary condition, each batch includes concentrated, intermediate and dispersed penalties. In three comparison conditions, we use one distribution throughout each run.

For each level of concentration, the same minimum number of items suffices to establish failure for both totals. We count the fewest items whose scores sum to at least 5.

| Concentration | Total of 6 | Total of 7 | Minimum number of items |
|---|---|---|---:|
| Concentrated | 3, 3, 0, 0, 0, 0 | 3, 3, 1, 0, 0, 0 | 2 |
| Intermediate | 2, 2, 2, 0, 0, 0 | 2, 2, 2, 1, 0, 0 | 3 |
| Dispersed | 2, 1, 1, 1, 1, 0 | 2, 1, 1, 1, 1, 1 | 4 |

One peer can relay several item scores, so the number of contacts may be smaller.
