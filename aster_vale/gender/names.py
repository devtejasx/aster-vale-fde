"""First-name gender lexicon + character n-gram Naive Bayes for unseen names.

The lexicon is a hand-curated list of common Indian given names (Hindu, Muslim,
Sikh, Christian, Parsi usage). Unseen names fall back to a multinomial Naive
Bayes over character n-grams (2-4 grams with word-boundary markers) trained on
the lexicon itself, which captures suffix patterns such as -esh/-endra (male)
and -ika/-preet+Kaur/-ita (female). No neural or transformer model is involved.
"""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

MALE = """
aadi aakash aarav aaryan abhay abhijit abhinav abhishek adil aditya ahmed ajay ajit akash akhil akshay
alok aman amar amit amitabh amol anand anil anirudh ankit ankur anmol anoop anshul anuj anup anurag
arjun arnav arun arvind aryan ashish ashok ashwin atul ayaan ayush azhar balraj bharat bhavesh brijesh
chandan chetan chirag daksh darshan deepak dev devansh devendra dhananjay dharmendra dheer dhruv dilip
dinesh farhan faisal gaurav girish gopal govind gurpreet harish harsh harshad hemant himanshu hitesh
imran irfan ishaan ivaan jagdish jai jatin jayant jitendra kabir kailash kamal kapil karan kartik
kaushal keshav kishore krishna kunal lalit lokesh madhav mahesh manish manoj mayank mehul mihir mohan
mohit mukesh nadeem naman narendra naren naresh naveen navin neel nikhil nilesh nitin om omkar pankaj
paras parth pawan piyush pradeep prakash pramit pranav prashant pratik praveen prem puneet raghav rahul
raj rajat rajeev rajendra rajesh rakesh ram ramesh ranbir ravi rayan rehan riaan rishabh ritesh rohan
rohit sachin sahil saket salman sameer sandeep sanjay sanjeev santosh sarthak satish saurabh shahid
shailesh shankar sharad shashank shivam shiv shubham siddharth sohail subhash sudhir sumit sunil suraj
suresh surya sushant tarun tejas tushar uday umesh varun vedant veer vijay vikas vikram vinay vineet
vinod vipul viren vishal vivek yash yogesh yusuf zayan zubair hamid arif asif danish kartikeya pritam
gautam lakshman manohar nalin nandan nitesh prabhat rakshit sagar sunny tanmay vaibhav vimal yuvraj
abdul anwar bilal feroz javed kasim mustafa nasir rizwan shoaib tariq wasim ajeet baldev gurdeep harjeet
inderjit jaswant kuldeep manpreet_m paramjit ranjit sukhwinder tejinder john joseph thomas peter paul kiran
"""

FEMALE = """
aarti aishwarya akanksha alina amrita anaya anika anita anjali ankita anu anushka aparna archana
arpita asha ayesha bhavna bhumika chhaya deepa deepika devika diksha divya durga ekta farina farzana
fatima gauri gayatri geeta gita hema hina isha ishita jaya jyoti kajal kalpana kamla kanika karishma
kavita kavya khushi kiran_f komal kriti kusuma kusum lakshmi lata leela leena madhu madhuri mala
mamta manisha manju maya meena meera megha mehak mira mona mohini monika nalini namrata nandini
neelam neha neetu nidhi nikita nirmala nisha nupur pallavi parveen payal pilasha pinki pooja poonam
prachi pragya pratibha preeti priya priyanka puja radha radhika rani rashmi reena rekha renu reva
rina ritu riya roshni ruchi rupa sadhana saira sakshi sana sangeeta sanjana sapna sarita savita seema
shabnam shalini shanti sharmila sheetal shikha shilpa shobha shreya shruti simran sita smita sneha
sonal sonia sudha suman sunita supriya sushma swati tanvi tanya tara trisha tulsi uma usha vandana
varsha vidya vineeta vrinda yamini zara zoya aaliya anam heena nazia rukhsana shazia tabassum
gurleen harleen jasleen jaspreet manpreet navneet rajwinder kaur mary sarah anna
"""


def _parse(block: str) -> set[str]:
    return {w.split("_")[0] for w in block.split()}


MALE_NAMES = _parse(MALE)
FEMALE_NAMES = _parse(FEMALE)
# Unisex in Indian usage (kiran, manpreet, ...) -> treated as unknown.
UNISEX = MALE_NAMES & FEMALE_NAMES
MALE_NAMES -= UNISEX
FEMALE_NAMES -= UNISEX


def _grams(name: str) -> list[str]:
    s = f"^{name.lower()}$"
    return [s[i : i + n] for n in (2, 3, 4) for i in range(len(s) - n + 1)]


@lru_cache(maxsize=1)
def _nb():
    counts = {"m": Counter(), "f": Counter()}
    for n in MALE_NAMES:
        counts["m"].update(_grams(n))
    for n in FEMALE_NAMES:
        counts["f"].update(_grams(n))
    vocab = set(counts["m"]) | set(counts["f"])
    totals = {k: sum(v.values()) for k, v in counts.items()}
    prior = math.log(len(MALE_NAMES) / len(FEMALE_NAMES))
    return counts, vocab, totals, prior


def char_ngram_log_odds(name: str) -> float:
    """log P(male|name) - log P(female|name) from the character n-gram NB."""
    counts, vocab, totals, prior = _nb()
    v = len(vocab) + 1
    lo = prior
    for g in _grams(name):
        lo += math.log((counts["m"][g] + 1) / (totals["m"] + v)) - math.log((counts["f"][g] + 1) / (totals["f"] + v))
    return lo


def name_gender(name: str) -> tuple[str, float, str]:
    """Return (gender, log_odds_male, source) for a first name.

    source is 'lexicon', 'char_ngram' or 'unisex'/'none'.
    """
    n = (name or "").strip().lower().strip(".,'\"")
    if not n or not n.isalpha() or len(n) < 2:
        return "Unknown", 0.0, "none"
    if n in UNISEX:
        return "Unknown", 0.0, "unisex"
    if n in MALE_NAMES:
        return "Male", 3.0, "lexicon"
    if n in FEMALE_NAMES:
        return "Female", -3.0, "lexicon"
    lo = max(-3.0, min(3.0, char_ngram_log_odds(n)))
    if abs(lo) < 1.0:
        return "Unknown", lo, "char_ngram"
    return ("Male" if lo > 0 else "Female"), lo, "char_ngram"
