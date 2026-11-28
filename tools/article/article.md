<!-- Source text for docs/_extra/walkthrough.html. Build with tools/article/build.py. -->
<!-- Charts: a line [[chart NAME | ALT | CAPTION]] places the chart in tools/article/data/NAME.json. -->

# How to Measure Long-Term Brand Effects When Your MMM Can't

*A Bayesian VECM ties brand metrics to base sales. Simulations test how much data it needs, how big the effect must be, and what happens when lifts fade.*

## 1. Introduction

Have you ever successfully justified increasing brand spend? Yeah, me neither! Part of the problem is that brand works slowly. A campaign raises awareness, which builds consideration over time, and eventually that shows up as an increase in sales, often long after the campaign has finished. An MMM is built for the short-term lift after a burst of spend, and in most of the MMMs I've seen the effect is gone within a couple of months.

However, there is research we can lean on, and more and more people seem to be adopting similar approaches lately. It started with Les Binet and Peter Field's [*The Long and the Short of It*](https://ipa.co.uk/knowledge/effectiveness-research-analysis/les-binet-peter-field) (2013), which made the case across the IPA databank. Peter Cain ([2022](https://doi.org/10.1016/j.ijresmar.2021.06.006)) then set out a way to measure it using a brand's own data, with cointegration tying brand metrics to base sales. More recently, [PyMC-Marketing](https://www.pymc-marketing.io/en/stable/notebooks/mmm/mmm_brand_metrics_long_term.html) and [Recast](https://getrecast.com/research-update-long-term-brand-effects/) have both built on the same idea.

Before we get into how these methods work, it helps to be clear about what they are trying to measure. Broadly, there are three ways sales can go after a campaign:

- **Adstock**, where the lift fades to zero within weeks. Most MMMs assume this.
- **A lasting lift**, where awareness moves to a new level and sales follow it up for good. Cain's method assumes this one.
- **A fading lift**, somewhere in between: awareness rises, then slowly drains back. My guess is that this is what happens for most brands.

[[chart fig01_three_ways | Three sketches of sales after a 13-week burst of spend: adstock fading to zero, a lasting lift, a fading lift | ]]

Which one you assume makes a big difference. If a lift lasts, a campaign earns much more over five years than it does in the first year. If it fades, it earns less, but still far more than adstock gives it credit for. The difficult part is that the data doesn't always tell you which one you have.

The aim of this article is to help you understand how these methods work and some of their pitfalls, so you can make up your own mind about whether to adopt them. In Part 1 we explain the method, a vector error correction model (VECM). In Part 2 we test it on the kind of data a real brand actually has: a few years of history, base sales taken from an MMM, and lifts that fade. Everything runs on simulated data, as this means we always know the right answer.

## 2. The problem with adstock

Let's start by understanding the problem with using a long adstock in your MMM to capture long-term effects.

In an MMM, weekly sales are explained by spend, price, seasonality and a baseline. Spend goes in through adstock, where each week keeps a share of the previous week's effect, so a burst of TV builds and then fades out over a few weeks. That works well for the question an MMM is usually asked, which is how this quarter's spend moved this quarter's sales.

However, it struggles with brand, as most of the effect comes long after the spend. The usual workaround is to give brand spend a second, much longer adstock, with a short decay for activation and a long one for brand building. Cain (2025) calls this the [adstock illusion](https://ideas.repec.org/a/aza/ama000/y2025v11i1p23-42.html).

The problem with this is the trend. Over a few years sales usually drift up or down, and a slowly decaying spend series drifts too. If you regress one on the other they will line up whether brand is driving sales or not. In practice the long adstock ends up soaking up the drift in the baseline, which tells you very little about how brand building works.

To show this, we simulated a baseline with a slow upward trend and no link to spend at all. The long adstock of brand spend climbs alongside it anyway, and the regression gives brand the credit.

[[chart fig02_adstock_trend | Five years of flighted brand spend, a baseline trend built with no link to spend, and the long adstock of spend fitted to it | ]]

Cain (2022) takes a different route using a VECM, which separates the two effects. Short-term activation is the week-to-week movement around base sales. Long-term brand building is the base itself: the level of sales that slowly moves with awareness and consideration.

To do this, the model needs the brand metrics alongside sales. It also has to treat the trends as information rather than something to strip out, and it needs a way for a change in awareness to carry through to consideration and then sales.

## 3. The brand funnel

Most of us will be familiar with the idea of a brand funnel. Marketing makes people aware of your brand, some of those people go on to consider it, and some of them eventually buy. Each step feeds the next, so if you get a lasting rise at the top of the funnel, you'd expect to see it further down too.

Brand trackers usually measure the middle of the funnel, with awareness (the share of people who know the brand) and consideration (the share who would think about buying it). Tracker data has a few problems of its own, which we come back to in section 11.

Awareness, consideration and sales together make up the system. By sales we mean base sales, so sales without the short-term lift from performance media and promotions.

Then there are the drivers. Brand spend, PR and sponsorship push on awareness, while things like interest rates and consumer confidence push on consideration from outside. None of these are moved by the brand in return.

<figure class="fig diagram"><div class="fig-h">Marketing moves awareness. Consideration and sales follow.</div><div class="system"><div class="sys-col"><div class="node drv">Brand spend</div><div class="node drv">PR reach</div><div class="node drv">Sponsorship reach</div></div><div class="arrow">→</div><div class="sys-col"><div class="node aw">Awareness<small>leads the system</small></div></div><div class="arrow">→</div><div class="sys-col macro"><div class="node drv">Interest rate</div><div class="varrow">↓</div><div class="node co">Consideration<small>follows awareness</small></div><div class="varrow">↑</div><div class="node drv">Consumer confidence</div></div><div class="arrow">→</div><div class="sys-col"><div class="node sa">Base sales<small>follows consideration</small></div></div></div><figcaption class="fig-cap">The simulated system. Drivers act from outside. The three brand series trend and are tied together.</figcaption></figure>

To walk through each step of the method, we simulated five years of weekly data for a brand like this. As we built it ourselves, we know the right answer at every step. The table below shows what we built in:

| What we built in | Setting |
|---|---|
| Funnel order | Drivers → awareness → consideration → sales |
| How far a lift carries | A lasting 1% rise in awareness ends up as about 0.9% in consideration and about 1.1% in sales |
| Who catches up | Sales close about a quarter of any gap to consideration each week, and consideration closes about a fifth of its gap to awareness. Awareness doesn't catch up to anything, because it leads |
| Weekly surprises | News and competitors hit all three series in the same week |
| Does a lift last? | Yes, for good |

In the rest of the article we will show how well the method recovers each of these from the data alone.

## 4. Why trending data fools regression

If you gave most analysts a brand tracker and a sales series, they'd probably start with a regression. Regression assumes each series is stationary, meaning it moves around a stable average and comes back to it after a shock.

Brand series usually aren't stationary, as awareness, consideration and sales tend to trend up or down over several years rather than moving around a stable average. You can check this with the Augmented Dickey-Fuller (ADF) test. On our simulated data, sales, awareness, consideration and the interest rate come out as non-stationary, while brand spend, PR, sponsorship and consumer confidence are stationary.

The trouble is that if you regress one trending series on another, the two will often look related when they aren't. This is known as a spurious regression, and it was first shown by [Granger and Newbold (1974)](https://doi.org/10.1016/0304-4076%2874%2990034-7).

To show this, we built two random walks completely independently of each other. When you regress one on the other, the slope comes out highly significant, and the leftover gap between them wanders around just as much as the series themselves do.

[[chart fig03_spurious | Two unrelated random walks, and what is left over after regressing one on the other | ]]

You might think we got unlucky with that pair, but across 1,000 pairs of unrelated random walks of five years each, 84% gave a slope significant at the 5% level.

The usual fix is to difference the data, so you model the weekly change rather than the level. Weekly changes are stationary, so the regression is safe, but differencing throws away the levels, and the levels are where the long-run story is. A campaign that lifts awareness for good only shows up in the level.

Instead, we need a way to keep the levels without being fooled by them, which is where cointegration comes in.

## 5. Cointegration: the drunk and her dog

Some trending series are tied together. Each one wanders on its own, but a weighted gap between them keeps coming back to a stable level. Series like these are called cointegrated. The gap is the cointegrating relationship, and its stable level is the long-run equilibrium. The idea comes from [Engle and Granger (1987)](https://doi.org/10.2307/1913236).

The best-known way of picturing it is Michael Murray's "A Drunk and Her Dog" (1994). A drunk leaves the pub and wanders home, and her path is a random walk. So is her dog's. If you watched either of them on their own, you would have no idea where they would be in ten minutes' time. However, whenever they drift too far apart she calls the dog and it comes back towards her. So both of them wander, but never too far from each other.

In our simulated data, one of these ties runs between consideration and sales. Both series trend, but the gap between log sales and roughly 1.25 times log consideration stays close to its average for the whole five years.

[[chart fig04_cointegration | Base sales and 1.25 times consideration over five years, and the gap between them | Left: both series as % from their average, in logs.]]

You can test for this using the ADF test from the last section: take the gap and check whether it is stationary. For the two unrelated random walks it isn't, but for sales and consideration it clearly is. This two-step check is known as the Engle-Granger test.

There is also a second tie in the data, between awareness and consideration. Two ties among three series leave one shared trend. In our data that trend belongs to awareness, which is why a lasting lift in awareness carries all the way through to sales.

The number of ties is called the cointegration rank. Once you have more than two series, Johansen's (1991) trace test finds it by asking in turn whether there are none, at most one or at most two, and stopping at the first answer it can't reject.

Now we know how many ties there are, we can build them into a model of how each series moves week to week. This is what the VECM does.

## 6. The VECM

A vector error correction model (VECM) models the weekly change in each brand series and splits it into five parts. Let's go through each part in turn.

<figure class="fig eqfig"><div class="fig-h">The VECM, term by term</div><div class="eqn"><span class="term"><span class="sym">Δ<b>y</b><sub>t</sub></span><span class="lab">Weekly change</span></span><span class="op">=</span><span class="term"><span class="sym"><b>αβ</b>′<b>y</b><sub>t−1</sub></span><span class="lab">Error correction</span></span><span class="op">+</span><span class="term"><span class="sym"><b>Γ</b>Δ<b>y</b><sub>t−1</sub></span><span class="lab">Momentum</span></span><span class="op">+</span><span class="term"><span class="sym"><b>Bx</b><sub>t</sub></span><span class="lab">Drivers</span></span><span class="op">+</span><span class="term"><span class="sym"><b>c</b></span><span class="lab">Growth</span></span><span class="op">+</span><span class="term"><span class="sym"><b>ε</b><sub>t</sub></span><span class="lab">Shock</span></span></div><figcaption class="fig-cap">y<sub>t</sub> holds the logs of base sales, awareness and consideration. x<sub>t</sub> holds the drivers.</figcaption></figure>

The left-hand side is this week's change in log sales, log awareness and log consideration. As they are in logs you can read the changes as percentages. The bold letters stand for all three series at once, so it is really three equations fitted together.

- **Error correction (αβ′y).** β′y<sub>t−1</sub> measures how stretched each tie from the last section was last week, for example how far sales sat from 1.25 times consideration. α then turns that stretch into this week's move. This is the term that keeps the series together.
- **Momentum (ΓΔy).** Some of last week's changes carry over into this week. If awareness jumped last week, part of that jump shows up in consideration now. These effects fade out within a few weeks.
- **Drivers (Bx).** This week's brand spend, PR and the other drivers push on each series. Drivers that move around a stable level go in as they are. A trending driver like the interest rate goes in as its weekly change, as the left-hand side is a weekly change and doesn't trend.
- **Growth (c).** A constant that lets each series grow at a steady rate.
- **Shock (ε).** Whatever happens this week that nothing in the model predicts. The three shocks are correlated, as news and competitors tend to hit all the series in the same week.

The part I find most useful in practice is α, as it tells you who closes the gap. If the drunk and her dog drift apart, someone has to move, and α tells you who. A series with a large α is a follower: it moves to close a stretched tie. A series with α near zero on every tie is the one leading.

In our simulated data, sales close about a quarter of their gap to consideration each week and consideration closes about a fifth of its gap to awareness. Awareness doesn't close either gap, and the fitted model picks this up correctly.

In other words, a lift in awareness never gets pulled back. Consideration and sales rise to meet it and stay there. This is why a campaign that moves awareness keeps paying back, while a lift in sales on its own gets pulled back within a few weeks.

To set up the model, we use Hannan-Quinn to pick the number of momentum lags and the rank test to pick the number of ties. Here that gives one week and two ties. We then fit the model using Bayesian sampling, which gives us the intervals we use from the next section onwards. Intervals are 89% unless stated otherwise.

Next, we use the fitted model to work out the return on investment of a campaign.

## 7. From a campaign to a response curve

To get the return on investment, we take a 13-week burst of brand spend and follow it through the model.

Before spend reaches awareness, it goes through the two steps you'll know from MMM: adstock, so the effect builds up and then tails off, and saturation, so each extra pound moves awareness a little less than the one before. Both sit inside the drivers term, so the rest of the model is unchanged.

One thing the VECM doesn't capture on its own is a same-week link between the brand series. Momentum only carries last week's awareness into this week's consideration. If awareness also moves consideration within the same week, you can't just add awareness as a driver, as the two share their weekly shocks and a regression would find a link even when there isn't one.

Following [Cain (2022)](https://doi.org/10.1016/j.ijresmar.2021.06.006), we estimate it with an instrumental variable instead. We assume brand spend only reaches consideration through awareness, so its effect on consideration divided by its effect on awareness gives the same-week link. The model then uses this link to pass part of each week's lift in awareness straight on to consideration. The assumption is a business judgement rather than something the data can settle for you.

From there, the ties pull consideration and sales up to meet the new level of awareness and hold them there. Adding up the extra sales each week gives you the return on the campaign. As the ties carry the lift forward, the total keeps growing the longer you look, so we report it at one year and at five. Doing this at different levels of spend gives you a response curve.

[[chart fig08a_lasting_curve | Response curves for a 13-week campaign within one and five years, for a brand whose lifts last, fitted with the VECM | Extra sales against no campaign. 1 is the true first-year return at current spend.]]

At current spend, the model underestimates the first-year return by about a fifth and the five-year return by about a sixth, but both intervals contain the truth. Because every lift lasts in this brand, the five-year return is much bigger than the first year's.

Keep in mind this is the method on clean data, with five years of weekly figures, a true base sales series and drivers that are set from outside the brand. Most real brands won't have all three, so in the next section we cover what happens when they don't.

## 8. How much data is enough?

Everything in Part 1 ran on five years of weekly data, but most brands have less than that. You might have a tracker that only started three years ago, or one that only reports monthly. To see how much this matters, we cut the simulated data four ways: weekly or monthly, over five years or three. Monthly data over three years leaves you with just 36 data points.

The size of marketing's effect matters too. In our simulated brand, marketing drives about half of the week-to-week movement in awareness. That is a large effect, so we also halved and quartered it, which leaves marketing driving about a fifth and then under a tenth of the movement. For each combination we simulated 20 versions of the brand, each with its own random shocks. For every one we then ran the rank test and measured the 5-year return on brand spend.

[[chart fig_data_rank | How often the rank test found two ties, for weekly and monthly data over three and five years | Pooled over the three effect sizes: 60 data sets per bar.]]

Let's start with the ties. A tie is a gap that keeps coming back, so you need a long run of data to see it happening. With five years of data the rank test found both ties about 85% of the time, but with three years it was only between a third and two in five. The size of the effect made little difference here, as the ties come from the shared trend rather than from marketing.

[[chart fig_data_size | The 5-year return as a share of the truth for weekly and monthly data over three and five years, for large, medium and small marketing effects | The median across 20 data sets of each fit's median and 89% interval, divided by the true return.]]

Next, the 5-year return. The intervals held the truth at least nine times in ten in every setting, so what matters is how wide they were. Two things set that: the number of data points and the size of the effect.

With the large effect, five years of weekly data put the return within about a quarter of the truth, while three years of monthly data gave anything from almost nothing to twice the truth. Each time we halved the effect, the intervals roughly doubled in width. With the small effect, even five years of weekly data gave an interval that reached zero in a quarter of the fits, and on the shortest data the prior pulled the estimate towards zero.

In the Bayesian fit's favour, at least it tells you this with a wide interval. When we fitted a classical model on 60 weeks of data, its 90% intervals for the ties only held the truth about 60% of the time.

## 9. Base sales from an MMM

Nobody observes base sales directly. In practice you will take them from an MMM, and there is more than one way of doing that. To test the options, we simulated total sales as the base plus a short-term layer: paid search and social (with carryover and diminishing returns), brand spend's same-week effect, promotions, seasonality and noise. We then gave the VECM four different versions of base sales, each on 20 data sets:

- The true base, which you only ever have in a simulation.
- Total sales minus the MMM's short-term contributions, week by week (minus MMM in the chart).
- Total sales as they are, with the short-term drivers moved into the VECM's sales equation instead.
- The MMM's trend, the smooth baseline that a lot of MMMs report.

[[chart fig_base_sales | The 1-year and 5-year return on brand spend as a share of the truth, for four versions of base sales | Twenty simulated brands. The median across data sets of each fit's median and 90% interval, divided by the truth.]]

The first three versions all put both the 1-year and the 5-year return within about 6% of the truth, and their intervals held the truth in at least 19 of the 20 data sets. A rough base matters less than you might expect, as the return mostly comes from the level base sales settle at, and the short-term noise around that level averages out.

The MMM's trend was the exception. It overstated the 1-year return by about a fifth and the 5-year return by about a sixth, and its intervals missed the truth in a quarter to a third of the data sets. The trend smooths away every wiggle in sales, which also made sales look about twenty times too slow to catch up with consideration, and in 13 of the 20 data sets it made sales look like the leader.

Of the versions a real team would have, total sales minus the MMM's short-term contributions and total sales as they are both did well. Therefore if your MMM team hands you their smoothed baseline, ask them for the contributions instead.

## 10. Letting lifts fade

So far, nothing pulls a lift back. Once a campaign moves awareness, the ties carry the whole lift through to sales and keep it there for good. Say you spent on brand for three years and then stopped. The model would assume awareness and sales never fall back. That is a strong assumption, and probably too strong for most brands: people forget brands, and competitors respond to your campaigns with their own.

To allow for this, we added a term that lets a lift fade, which we call the drain. Each week, part of the lift from past spend drains away, and how much is controlled by two numbers: the share of each lift that eventually drains, and its half-life. With a share of zero, the model is exactly the VECM from Part 1. Unlike a long adstock, the drain doesn't end up fitting the trend in sales, as the ties have already dealt with the trends.

We then simulated two more versions of the brand, one where half of each lift drains away and one where all of it does, both with a one-year half-life, and fitted all three brands with the drain included.

[[chart fig08_response_curves | Response curves for a 13-week campaign within one and five years, for a brand whose lifts last, half fade or all fade | Extra sales against no campaign. 1 is the true first-year return at current spend if lifts last. Each brand fitted with the drain.]]

Over the first year the three brands look very similar, and the intervals contain the truth for all three. Over five years, though, the true returns are 6.2, 4.3 and 2.1, while the model gives 4.0, 3.7 and 3.2, pulling all three towards the middle. So the drain can tell you the first year with some confidence, but it struggles to tell you which kind of brand you have.

Leaving the drain out altogether is worse. On brands where the whole lift fades, with half-lives anywhere from six months to two years, the VECM without the drain overstated the 5-year return by 2 to 6 times, and its intervals missed the truth in all 15 fits.

Therefore if you use this method, I would include the drain. If your brand's lifts do last, it will understate the 5-year return (4.0 against a true 6.2 in our simulation), but if they fade and you leave it out, you could overstate the return several times over. When you are using the result to ask for more budget, underestimating is the safer mistake to make.

## 11. Brands without a tracker: share of search

Everything so far assumes you have a brand tracker with years of weekly data. A lot of brands have nothing like that, and even if you do, trackers come with three problems:

- Consideration can follow category demand. It can rise simply because more people are in the market, rather than because of anything the brand did.
- Awareness can follow sales. Part of that is real, as people who buy a brand know it (Barwise and Ehrenberg 1985), but I suspect part of it is response bias. Trackers are weighted to match the population on age, gender and region, but not on whether people buy your brand. If customers are more likely to answer, measured awareness rises as sales grow, and the model could read sales as the leader.
- Tracker samples are often small, so the weekly figures can be noisy.

Share of search is a cheap stand-in, defined as a brand's searches as a share of all searches for brands in its category. Les Binet [introduced it at the IPA in 2020](https://ipa.co.uk/news/binet-presents-fast-cheap-predictive-share-of-search-metric/), showing that in cars, energy and mobile phones it tracked share of market and moved ahead of it, by up to a year in the case of cars.

It fits this method well for two reasons. Google Trends gives you weekly data for up to five years and monthly data going back to 2004, so the history is there. Share of search also trends over time in the same way awareness does, so it can be tied to base sales.

<figure class="fig diagram"><div class="fig-h">A brand system without a tracker</div><div class="system"><div class="sys-col"><div class="node drv">Brand spend</div><div class="node drv">PR reach</div><div class="node drv">Sponsorship reach</div></div><div class="arrow">→</div><div class="sys-col"><div class="node aw">Share of search<small>leads, if it works</small></div></div><div class="arrow">↔</div><div class="sys-col macro"><div class="node drv">Category searches</div><div class="varrow">↓</div><div class="node sa">Base sales<small>follows share of search</small></div></div></div><figcaption class="fig-cap">A sketch, not a fitted model. Two brand series with at most one tie. Category searches stand in for how many people are in the market.</figcaption></figure>

Whether it works comes down to two questions. The first is whether it leads. Some branded searches come from existing customers just looking for the website, and that part follows sales rather than driving them. The VECM can test this for you, because if share of search closes part of its gap to sales each week, it's a follower.

The second is whether it measures brand or activation. Binet found that advertising moves share of search in two ways, with a large short-term effect that fades quickly and a smaller one that builds up over time. That short-term part is activation sitting inside a series that is meant to measure the brand. This is the same base sales problem from section 9, just turning up somewhere new.

More research is needed here, ideally on real brands that have both a tracker and share of search to compare.

## 12. Summary

Brand spend is hard to justify because an MMM only sees the short-term lift after a campaign and misses the slow climb in base sales. Giving brand spend a longer adstock doesn't fix this, as it ends up fitting the trend in sales whether or not brand caused it.

A VECM takes a different approach. It ties sales to awareness and consideration, tells you which series leads, and turns a campaign into a response curve. On clean simulated data, its intervals contained the true return at both one and five years.

The simulation study then showed where it gets harder. You need around five years of data to find the ties reliably, and small effects give wide intervals even then. For base sales, total sales minus the MMM's short-term contributions worked well, but the MMM's smoothed trend overstated the return. If lifts fade, the model can still tell you the first-year return, but over five years it struggles to tell lasting and fading brands apart, so include a drain term. And if you don't have a tracker you can trust, share of search might work in its place, but it needs more testing.

So can you use this to justify more brand spend? I think it gets you a lot closer than an MMM on its own. Hopefully this gives you enough to make up your own mind.

Everything in this article was fitted with [bayesian_vecm](https://github.com/raz1470/bayesian_vecm), an open-source Python package. If you want to try it on your own brand, the best place to start is [the notebook built for your own data](https://github.com/raz1470/bayesian_vecm/blob/main/notebooks/guides/08_response_curves_on_your_data.ipynb), where you edit one cell and it runs every check in order and draws the response curves.

### References

- Barwise, T. P. and Ehrenberg, A. S. C. (1985). Consumer beliefs and brand usage. *Journal of the Market Research Society*, 27(2), 81–93.
- Binet, L. and Field, P. (2013). *The Long and the Short of It: Balancing Short and Long-Term Marketing Strategies.* IPA.
- Binet, L. (2020). Share of Search as a predictive measure. IPA EffWorks Global 2020.
- Cain, P. M. (2022). Modelling short- and long-term marketing effects in the consumer purchase journey. *International Journal of Research in Marketing*, 39(1), 96–116.
- Cain, P. M. (2025). Long-term advertising effects: The Adstock illusion. *Applied Marketing Analytics*, 11(1), 23–42.
- Engle, R. F. and Granger, C. W. J. (1987). Co-integration and error correction: Representation, estimation, and testing. *Econometrica*, 55(2), 251–276.
- Granger, C. W. J. and Newbold, P. (1974). Spurious regressions in econometrics. *Journal of Econometrics*, 2(2), 111–120.
- Johansen, S. (1991). Estimation and hypothesis testing of cointegration vectors in Gaussian vector autoregressive models. *Econometrica*, 59(6), 1551–1580.
- Murray, M. P. (1994). A drunk and her dog: An illustration of cointegration and error correction. *The American Statistician*, 48(1), 37–39.
