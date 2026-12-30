# Lesson: counting the immune cells in a tumor

This lesson stands alone. You need no biology, no code and no pictures. Every term is explained when it first appears. Numbers
in brackets, like [3], point to the sources file. Results without a bracket come from this project.

## 1. The problem

A tumor is not only cancer cells. Cut a thin slice of a breast tumor, put it under a microscope, and you see islands of cancer cells
in a sea of other tissue. The islands are called **tumor nests**. The sea between them is the **stroma**: fibers, blood vessels and
the cells that build them. It is the packing material of the body.

In some tumors the stroma is almost empty. In others it is crowded with small, round, dark cells. These are **lymphocytes**, white blood
cells of the immune system, and their relatives the **plasma cells**, which make antibodies. When they have moved into a tumor they are called
**tumor-infiltrating lymphocytes**, or **TILs**.

Their presence means that the body has noticed the tumor. And it matters for the patient, above all in **triple-negative breast
cancer**. That is a type without the three targets that most breast cancer drugs need: the estrogen receptor, the progesterone
receptor and HER2.

- A study that pooled 2,148 patients from nine studies found that the TIL score added information about the future that tumor size and
  lymph nodes did not give. The average score was 23% [4].
- A 2024 study looked at 1,966 patients who had surgery but no chemotherapy. Among those with the earliest stage, 94% of patients with
  a TIL score of 50% or more had no distant spread and were alive after five years. With a score below 30% it was 78% [5].

This does not mean that TILs decide the treatment today. A 2026 review calls the right cut-off for treatment decisions an open question.
Trials are now testing whether patients with many TILs can safely have less chemotherapy [6].

There is one more attraction. The slide needs no special stain. It uses **H&E**, hematoxylin and eosin, the pink and purple dye that
nearly every tissue slide in the world receives. The information is already there. Somebody only has to read it.

## 2. The rule

An international working group published the method [1]. It fits in a few lines.

1. Look only inside the border of the invasive tumor.
2. Look only at the stroma, not at the tumor nests.
3. Estimate what percentage of the **stromal area** is covered by lymphocytes and plasma cells.
4. Leave out dead tissue, normal glands, tumor that has not yet broken out of its duct (called **in-situ** tumor) and damaged areas.
5. Give the **average** over the tumor. Do not hunt for the most crowded spot, the **hotspot**.

The result is the **stromal TIL score**, for example 20%.

Two details trip people up. First, it is a percentage of *area*, not of cells. "20%" does not mean that one cell in five is
a lymphocyte. Second, lymphocytes never pack like bricks. So even a score of 100% still leaves small gaps between the cells [1].

Compare this with other scores. In scores such as Ki-67 (a stain that marks dividing cells) or HER2 (a stain on the cell surface), the question is "how many tumor cells are stained?". Here there is no stain to follow, and
the denominator is not a number of cells. It is a **region**. Before anyone can count, somebody has to decide where to look. That decision
turns out to be the heart of this project.

## 3. A worked example by hand

Take a small field, 200 micrometers wide and 100 high. A micrometer, written µm, is a thousandth of a millimeter. The left half is a tumor
nest. The right half is stroma. You count 20 TILs in the stroma.

**Step 1, the region.** The stroma measures 100 x 100 = 10,000 µm². That is 0.01 square millimeters.

**Step 2, the cells.** 20 TILs in 0.01 mm² make 2,000 TILs per mm². This is the **density**.

**Step 3, the area.** To turn cells into covered area, each TIL needs a size. A published open program gives each one a square of 8 by 8 µm,
which is 64 µm² [12]. So 20 TILs cover 20 x 64 = 1,280 µm². Divide by 10,000. The score is **12.8%**.

Now change one thing. A second reader looks at the same picture and says: the outer half of that stroma is normal tissue, leave
it out. Suppose all 20 TILs sit in the part that remains. The region is now 5,000 µm² and the score is 1,280 / 5,000 = **25.6%**.

Same tissue, same cells, double the score. Nobody miscounted. They looked at different places.

One warning about step 3. The 64 µm² is a convention, not a measurement. With 128 µm² per cell the example would score
25.6% too. So a computer's percentage must not be compared with a clinical cut-off unless the two have been matched first.

## 4. How the computer does it

The program has to answer two questions at once: what tissue is this, and where are the TILs?

A small **neural network** does both. A neural network is a program that learns from examples instead of rules. This one looks at a
piece of the image and produces two maps. The first map says for every spot whether it is tumor or gland, stroma, or something to leave
out, such as dead tissue and blood. The second map lights up at the center of each TIL. The program keeps every peak that is bright enough, drops the TILs
that are not in stroma, gives each one its 64 µm², counts overlapping areas once, and divides by the stroma.

**The simple rival.** A result means little without something to beat. So a second program does the same job with hand-made rules and no
learning. It separates the purple dye from the pink one, outlines dark blobs, and calls small round dark ones TILs. Wherever other nuclei are crowded, it calls the area tumor.

**The examples.** The network learned from **PanopTILs**, a public collection of 1,349 breast cancer images from 150 patients [10, 13]. People had
drawn the tissue regions by hand. The patients were split four ways:

- 83 patients to learn from.
- 12 patients to choose settings, such as how bright a peak must be.
- 20 patients to measure how wrong the program usually is.
- 35 patients for the test. They come from three whole hospitals that appear nowhere else.

Keeping whole hospitals apart matters. Hospitals stain and scan slides in their own way. If the same hospital is in both the
learning set and the test set, the program can look better than it is.

## 5. Two surprises in the data

**The ruler was wrong.** The files say that one pixel is 0.25 µm wide. Something looked off, so it was measured. A second collection, NuCLS, holds small
fields from the same slides at a known size [14]. The project searched for each field inside the larger images, like finding a puzzle piece on the
box lid, and noted how much it had to be shrunk to fit. In all 106 patients where this worked, the answer was the same to within 1%: one pixel is **0.30 µm**,
not 0.25. Patches from a third collection confirmed it: 24 of 25 matched, all at the size that 0.30 predicts, give or take 2%.

A 20% error in length sounds small. But areas grow with the square: 1.2 x 1.2 = 1.44. Anyone who trusts the file reports **44% too many**
TILs per square millimeter. In sound terms, this is a microphone with a wrong calibration value. Every recording sounds fine, and every level
you report is off by the same amount.

**The teacher was a machine.** People had labeled only the cells in small fields. The other cell labels were filled in by another
computer model [10]. (Where people's labels existed for a learning patient, the network was given those instead.) In the test hospitals, those machine-made labels were compared with the ones made by people. Out of 2,415 TILs marked by people, they had
found 59%. Inside tumor nests they had found none at all, because the labels were tied to the tissue: a cell in tumor was simply called a tumor cell.

So whenever this lesson says "the labels", ask which labels. Below, *finding* the TILs is judged only against people. But the *score* of the test hospitals is
compared with a score in which about 95% of the TILs were marked by that other model. On the European slides, people marked everything.

## 6. Results at home

On the 35 patients from the three unseen hospitals:

- **Finding the stroma.** The **Dice** score was 0.93. Dice measures the overlap of two outlines: 1 is a perfect match and 0 is no
  overlap.
- **Finding the TILs**, against people's labels. The **F1** score was 0.71. F1 falls when cells are missed and when false ones are
  added, and 1 is perfect. The simple rules reached 0.53. The kind of machine-made labels the network had mostly learned from reached 0.65, so the
  student ended up a little better than its teacher, though with this many patients the gap could be luck.
- **The score itself**, against the score computed from the labels. The **ICC** was **0.83**, with a 95% interval from 0.72 to 0.90.
  (Such an interval shows how far the number could move with another set of similar patients.) ICC, the intraclass correlation coefficient,
  asks whether two readers give the same *number*, not only the same order. 1 is perfect and 0 is no agreement. The simple rules reached 0.61.
- **The order of the patients** from low to high was almost right: a rank correlation of 0.95.

There is one steady fault. The network reads about **5.5 percentage points too high**, on a middle score of 12%. Most of that comes from cells and not from
regions. When the network's cells were replaced by the label cells, the gap fell to 0.7 points. And part of the fault lies with the
labels, which miss real TILs, as section 5 showed.

A fair remark on the simple side: a version that skips the stroma step and counts TILs over tumor and stroma together got an ICC of 0.89 here. Its two
errors, too many cells and too large an area, appear to cancel. A good number is not always a good method.

## 7. Results away from home

Then came the exam that matters. The **TIGER** collection holds 44 slides from laboratories in the Netherlands and Belgium [15]. Pathologists had
marked the tissue and 10,236 TILs. The network had never seen them, and no setting was changed.

It failed. The ICC fell from 0.83 to **0.23**, with an interval from about 0 to 0.53. That is close to no agreement.

Looking at the pictures showed why. These regions include everything a slide can hold: fat, blood vessels, normal tissue, bare glass. The training
images held almost none of that. The network had only ever learned "tumor, stroma, a little debris". So it called 92% of the
tissue that should be left out "stroma". A field of fat cells became an enormous denominator.

The cells were a problem too. F1 was only 0.42. In the pictures that were looked at, some slides were paler than the training images, and small dark tumor cells were sometimes taken for TILs.

Which step did more harm? Swap one step at a time and see. Let a person draw the stroma and let the network only find the cells: the ICC rises to **0.66**.
Do the reverse, network stroma and human cells: it rises to **0.51**. By the order of the patients it is the other way round, 0.75 against 0.85. With 44 slides the
difference between the two could be chance. So the honest answer is that both steps broke, and repairing one is not enough.

Three lessons hide in this failure.

1. **A test at home says little about travel.** The three hospitals were new, but their images had been picked in the same way as the training images.
2. **Check what the average error hides.** The typical gap on the European slides was only 2.5 points, better than the 5.6 at home. But those slides score very low, with a
   middle value of 2%. Always answering "2%" would also be off by 2.5 points. The error looks small because there was little to get wrong.
3. **A range that holds can still be useless.** See the next section.

## 8. Can it be repaired?

Two quick repairs were tried after the failure was known. The first said that very bright spots are glass or fat, never stroma. The second counted only stroma close to
tumor. Neither helped. The ICC stayed between 0.08 and 0.17.

Then a proper repair. The 44 slides were split into two halves. The network learned a little more from one half, 22 slides, and was tested on the other. Then the
halves changed places, so that every slide was judged by a network that had never seen it.

| On the European slides | Before | After 22 local slides |
|---|---|---|
| Stroma found (Dice) | 0.52 | 0.75 |
| Tissue to leave out, found (Dice) | 0.12 | 0.87 |
| TILs found (F1) | 0.42 | 0.56 |
| Agreement of the score (ICC) | 0.23 | 0.36 |

At home nothing was lost (checked for one of the two networks). So a small number of local examples taught the network what fat is. But 0.36 is still poor. With scores this low, a
handful of wrong cells changes the ranking. The honest conclusion: local slides helped the regions a lot and the final score only a little, and this
program is not ready for a new laboratory. The open programs in the published TIGER study also varied from place to place. Their correlation with pathologists averaged 0.61
and ran from 0.26 to 0.85, and the authors point to the choice of region as one reason [11].

## 9. How sure is one answer?

One number without a range invites false trust. The program gives two ranges, because there are two questions.

**What if I had looked elsewhere?** Take a square window of 200 by 200 µm and slide it over the whole stroma of one patient. Every
position gives a score. Over the 35 test patients, the middle value for the whole stroma was 12%. Within one patient, the spread between a low window and a high one, leaving out the
extreme 5% at each end, was typically **23 points**. The hottest window typically gave 39%. This spread is not an error. It is the tumor being uneven. It is also why the guideline asks for an
average. In sound terms, it is the difference between the loudest second of a recording and its mean level.

**How far is the computer from the labels?** The 20 patients kept aside answer this. The program was compared with the labels on each of them, and the error that covers 90% of
such cases became the range. The method is called **conformal prediction**. Its promise is simple: for new patients *like these*, the range will contain the
label score about nine times in ten. On the test hospitals it held for 34 of 35.

On the European slides it held for 42 of 44, and yet the program had failed there. How can that be? The scores were low and the ranges were wide enough to contain almost any
low score. The range was true and told you nothing. So always ask two questions of a range: does it hold, and is it narrow enough to be useful?

## 10. People disagree too

Is a computer that is off by five points bad? Compared with whom?

A public study let 30 readers score 640 small regions, 6,021 readings in all [8, 9]. This project calculated how far two readers of the *same* region are apart. The average
was **8.6 points**. It grows with the score:

| Average score of the region | Average difference between two readers |
|---|---|
| 0 to 5% | 4.0 points |
| 5 to 10% | 6.7 points |
| 10 to 20% | 11.2 points |
| 20 to 40% | 20.1 points |
| 40 to 100% | 22.7 points |

Readers did not even agree on what can be scored. In 23% of the regions, more than a tenth of the readers took the other side on whether the region was fit for scoring at all.

These are other slides than ours. So the table says how hard the task is. It does *not* say that the program is as good as a person.

People can improve. In a first exercise with 32 pathologists the ICC was 0.70. In a second one they scored at least three areas and used reference pictures, and it rose to 0.89 [2, 7]. The largest
cause of disagreement was the uneven spread of the TILs [2]. It is the same lesson again: where you look.

## 11. What this project cannot say

- The score was compared with labels, never with a pathologist's own percentage. The images of the reader study need an account, so they were not used.
- It says nothing about survival or treatment. No patient outcomes were used.
- It cannot tell stroma around invasive cancer from stroma around normal or in-situ glands. The rule says to leave those out.
- It reads pieces of slides, not whole slides.
- The European test has been looked at. Any better version needs a new test set to prove it.

## 12. Five questions to check yourself

**1. A field has 0.05 mm² of stroma with 150 TILs, none overlapping. What are the density and the score, at 64 µm² per TIL?**
Density: 150 / 0.05 = 3,000 per mm². Score: 150 x 64 = 9,600 µm², divided by 50,000 µm², is 19.2%.

**2. Why is a TIL score of 20% not the same as "20% of the cells are lymphocytes"?**
The denominator is stromal area, not a number of cells. In stroma with few other cells, most cells can be TILs while the covered area is small.

**3. The image file states 0.25 µm per pixel but the truth is 0.30. What happens to the density?**
Real areas are 1.44 times larger than you think, so you report 1.44 times too many cells per square millimeter.

**4. The network's average error was smaller on the European slides than at home. Why is that not good news?**
Nearly all those scores were very low. Always answering the middle value was just as close. The ICC, 0.23, shows that the program could not tell the
patients apart.

**5. How can you find out which step of a program causes its error?**
Replace one step at a time with the human answer. Here human regions raised the ICC from 0.23 to 0.66, and human cells raised it to 0.51. Both steps were
broken, and 44 slides were too few to say which was worse.
