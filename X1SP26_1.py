"""This takes the code from homework 4 problem 1 solution for most of the setup.
The modifications were made in the main() function to run for two companies, and
run a one-sided t-test to test the claims of the companies."""

#region imports
import math
from random import random as rnd
from numericalMethods import Simpson, Secant
from copy import deepcopy as dc
from matplotlib import pyplot as plt
import scipy.stats as stats
import numpy as np
#endregion

#region functions
def ln_PDF(args):
    '''
    Computes f(D) for the log-normal probability density function.,
    :param args: (D, mu, sigma)
    :return: f(D)
    '''
    D, mu, sig = args  # unpack the arguments
    if D == 0.0:
        return 0.0
    p = 1/(D*sig*math.sqrt(2*math.pi))
    _exp = -((math.log(D)-mu)**2)/(2*sig**2)
    return p*math.exp(_exp)

def tln_PDF(args):
    """
    compute the value of the truncated log-normal probability density function
    :param args: tuple (D, mu, sig, F_DMin, F_DMax)
    :return: f(D)
    """
    D, mu, sig, F_DMin, F_DMax = args
    return ln_PDF((D, mu,sig))/(F_DMax-F_DMin)

def F_tlnpdf(args):
    '''
    This integrates the truncated log-normal probability density function from D_Min to D and returns the probability.
    :param args: tuple (mu, sig, D_Min, D_Max, D, F_DMax, F_DMin)
    :return:
    '''
    mu, sig, D_Min, D_Max, D, F_DMax, F_DMin = args
    if D>D_Max or D<D_Min:
        return 0

    P = Simpson(lambda args: tln_PDF((D,mu, sig, F_DMin, F_DMax)), (mu, sig, D_Min, D))
    return P

def makeSample(args, N=100):
    """
    This function uses the truncated log-normal probability density function to compute D for each of the N random probabilities
    in the sample size.
    :param args: a tuple (ln_Mean, ln_sig, D_Min, D_Max, F_DMax, F_DMin)
    :param N: number of items in the sample
    :return: d_s a list of rock sizes
    """
    ln_Mean, ln_sig, D_Min, D_Max, F_DMax, F_DMin = args # unpack args
    # use random to produce uniformly distributed probability values and the truncated log-normal PDF to get values for D
    probs = [rnd() for _ in range(int(N))]  # the uniformly random list of probabilities
    # using Secant and a lambda function that equates to zero when the proper value of D is chosen:  integral(f_trunc, D_Min, D) - P
    # I'm doing this inside a list comprehension, but it could be done with a regular function and a for loop.
    d_s = [Secant(lambda D: F_tlnpdf((ln_Mean, ln_sig, D_Min, D_Max, D, F_DMax, F_DMin)) - probs[i], D_Min, (D_Max + D_Min) / 2, 30)[0] for i in range(len(probs))]
    return d_s

def sampleStats(D, doPrint=False):
    """
    This function computes the mean and variance of the values listed in D
    :param D: a list of values
    :param doPrint: bool,print feedback if True
    :return: (mean, var)
    """
    N=len(D)
    mean = sum(D)/N
    var=0
    for d in D:
        var += (d-mean)**2
    var /= N-1
    if doPrint == True:
        print(f"mean = {mean:0.3f}, var = {var:0.3f}")
    return (mean, var)

def getPreSievedParameters(args):
    """
    Function to prompt user to input the mean and standard deviation for the log-normal probability density function
    :param args: default values (mean_ln, sig_ln)
    :return: (mean_ln, sig_ln)
    """
    mean_ln, sig_ln = args
    st_mean_ln = input(f'Mean of ln(D) for the pre-sieved rocks? (ln({math.exp(mean_ln):0.1f})={mean_ln:0.3f}, where D is in inches):').strip()
    mean_ln = mean_ln if st_mean_ln == '' else float(st_mean_ln)
    st_sig_ln = input(f'Standard deviation of ln(D) for the pre-sieved rocks? ({sig_ln:0.3f}):').strip()
    sig_ln = sig_ln if st_sig_ln == '' else float(st_sig_ln)
    return (mean_ln, sig_ln)

def getSieveParameters(args):
    """
    A function to prompt user for the sieve parameters
    :param args: (D_Min, D_Max)
    :return: (D_Min, D_Max)
    """
    D_Min, D_Max = args
    st_D_Max = input(f'Large aperture size? ({D_Max:0.3f})').strip()
    D_Max = D_Max if st_D_Max == '' else float(st_D_Max)
    st_D_Min = input(f'Small aperture size? ({D_Min:0.3f})').strip()
    D_Min = D_Min if st_D_Min == '' else float(st_D_Min)
    return (D_Min, D_Max)

def getSampleParameters(args):
    """
    A function to prompt user for sample parameters
    :param args: (N_samples, N_SampleSize)
    :return: (N_samples, N_SampleSize)
    """
    N_samples, N_sampleSize = args
    st_N_Samples = input(f'How many samples? ({N_samples})').strip()
    N_samples = N_samples if st_N_Samples == '' else float(st_N_Samples)
    st_N_SampleSize = input(f'How many items in each sample? ({N_sampleSize})').strip()
    N_sampleSize = N_sampleSize if st_N_SampleSize == '' else float(st_N_SampleSize)
    return (N_samples, N_sampleSize)

def getFDMaxFDMin(args):
    """
    A function to compute F_DMax, F_DMin using the log-normal distribution
    :param args: (mean_ln, sig_ln, D_Min, D_Max)
    :return: (F_DMin, F_DMax)
    """
    mean_ln, sig_ln, D_Min, D_Max = args
    F_DMax = Simpson(ln_PDF,(mean_ln, sig_ln, 0,D_Max))
    F_DMin = Simpson(ln_PDF,(mean_ln, sig_ln, 0,D_Min))
    return (F_DMin, F_DMax)

def makeSamples(args):
    """
    A function to make samples and compute the sample means
    :param args: (mean_ln, sig_ln, D_Min, D_Max, F_DMax, F_DMin, N_sampleSize, N_samples, doPrint)
    :return: Samples, Means
    """
    mean_ln, sig_ln, D_Min, D_Max, F_DMax, F_DMin, N_sampleSize, N_samples, doPrint = args
    Samples = []
    Means = []
    for n in range(int(N_samples)):
        # Here, I am storing the computed probabilities and corresponding D's in a tuple for each sample
        sample = makeSample((mean_ln, sig_ln, D_Min, D_Max, F_DMax, F_DMin), N=N_sampleSize)
        Samples.append(sample)
        # Step 3:  compute the mean and variance of each sample and report to user
        sample_Stats = sampleStats(sample)
        Means.append(sample_Stats[0])
        if doPrint == True:
            print(f"Sample {n}: mean = {sample_Stats[0]:0.3f}, var = {sample_Stats[1]:0.3f}")
    return Samples, Means

def main():
    '''
    This program simulates a gravel production process where the initial distribution of rock sizes follows a log-normal
    distribution that is sieved between two screens.  It then randomly samples from the truncated distribution to produce
    11 samples of 100 rocks each and computes the mean and variance of each sample as well as the mean and variance of
    the sampling mean.
    Step 1:  use input to get mean of ln(D), stdev of ln(D), Dmax, and Dmin, N_samples, N_sampleSize
    Step 2:  use random to produce uniformly distributed probability values and the truncated log-normal PDF to get values for D
    Step 3:  compute the mean and variance of each sample and report to user
    Step 4:  compute the mean and variance of the sampling mean and report to user
    :return: nothing
    '''
    # setup some default values
    mean_ln = math.log(2)  # units are inches
    sig_ln = 1
    D_Max = 1
    D_Min = 3.0/8.0
    N_samples = 11
    N_sampleSize = 100
    goAgain = True

    while (goAgain == True):
        # Step 1:  use input to get mean of ln(D), stdev of ln(D), Dmax, and Dmin, N_samples, N_sampleSize for the two companies
        print("Rock specifications")
        mean_ln, sig_ln = getPreSievedParameters((mean_ln, sig_ln))
        print("\nSampling specifications")
        N_samples, N_sampleSize = getSampleParameters((N_samples, N_sampleSize))
        print("\n Aperture specifications of company A")
        D_Min, D_Max = getSieveParameters((D_Min, D_Max))
        F_DMin, F_DMax = getFDMaxFDMin((mean_ln, sig_ln, D_Min, D_Max))
        print("\n Aperture specifications of company B")
        D_Min2, D_Max2 = getSieveParameters((D_Min, D_Max))
        F_DMin2, F_DMax2 = getFDMaxFDMin((mean_ln, sig_ln, D_Min2, D_Max2))
        alpha = 0.05

        #Sample data from each company
        print("\nSamples of Company A")
        Samples, Means = makeSamples((mean_ln, sig_ln, D_Min, D_Max, F_DMax, F_DMin, N_sampleSize, N_samples, True))
        print("\nSamples of Company B")
        Samples2, Means2 = makeSamples((mean_ln, sig_ln, D_Min2, D_Max2, F_DMax2, F_DMin2, N_sampleSize, N_samples, True))
        stats_of_Means = sampleStats(Means)
        stats_of_Means2 = sampleStats(Means2)
        print(f"\nMean of the sampling mean A:  {stats_of_Means[0]:0.3f}")
        print(f"Variance of the sampling mean A:  {stats_of_Means[1]:0.6f}")
        print(f"Mean of the sampling mean B:  {stats_of_Means2[0]:0.3f}")
        print(f"Variance of the sampling mean B:  {stats_of_Means2[1]:0.6f}")

       #One-sided t-test calculation
        t_stat, p_value = stats.ttest_ind(Samples2, Samples, equal_var=False, alternative='less') #This requires an array to run t-test
        print(f"\n Statistical Test (1-Sided T-Test, α={alpha})")
        print(f"T-statistic: {t_stat.all():.4f}")
        print(f"P-value: {p_value.all():.4f}")

        #One-sided t-test result evaluation tree
        if p_value.all() < alpha:
            print("\nConclusion: Reject the null hypothesis.")
            print("Supplier B's claim is supported: Their gravel is significantly smaller.")
        else:
            print("\nConclusion: Fail to reject the null hypothesis.")
            print("Supplier B's claim is not statistically supported.")

        #Asks user if they want to try a new test
        goAgain = input('Go again? (No)').strip().lower().__contains__('y')

#endregion

if __name__ == '__main__':
    main()