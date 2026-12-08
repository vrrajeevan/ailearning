import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
sns.set()
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
import itertools
import matplotlib
from numpy import argmax
from sklearn.metrics import precision_recall_curve
import pickle as pkl

if(not os.path.exists('data/seaborn')):
    print("Downloading seaborn data...")
    data = pd.read_csv("data/Social_Network_Ads.csv")
    print(data)
    #data.shape
    data.columns = ["UserID", "Gender", "Age", "EstimatedSalary", "Purchased"]
    #data.info()

    X = data[['UserID' , 'Gender', 'Age',  'EstimatedSalary']] # Separte explanatory variables
    y = data[['UserID' , 'Purchased']] # Sepearte target variable
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.20, random_state = 0) # Split into train and test set
    X_valid, X_test, y_valid, y_test = train_test_split(X_test, y_test, test_size = 0.25, random_state = 0) # Split into validation and test set

    # Save the data
    train = pd.merge(X_train, y_train, on = 'UserID') # Build train set
    valid = pd.merge(X_valid, y_valid, on  = 'UserID') # Build validation set
    test = pd.merge(X_test, y_test, on  = 'UserID') # Build test set
    print("Print train data#####")
    #print(train.describe(include='all'))
    print(train[['EstimatedSalary']])
    fig, axarr = plt.subplots(2, 2, figsize=(10, 8))
    sns.distplot(train[['EstimatedSalary']],bins=10, kde=False, rug=True, ax=axarr[0][0]).set_title("EstimatedSalary", fontsize=14)
    sns.distplot(train[['Age']],bins=5, kde=False, rug=True, ax=axarr[0][1]).set_title("Age", fontsize=14)
    sns.countplot(x ='Gender', data = train, ax=axarr[1][0]).set_title("Gender", fontsize=14)
    sns.countplot(x ='Purchased', data = train, ax=axarr[1][1]).set_title("Whether Purchased", fontsize=14)
    plt.subplots_adjust(hspace=.6)
    sns.despine()


    # Data exploration
    print("Data exploration")
    df = train

    def prehist(x):
       yes = df[x][df['Purchased'] == 1]
       no = df[x][df['Purchased'] == 0]
       return yes, no

    # Create a histogram of the age group of the users over the two classes of the target variable
    plt.rcParams["figure.figsize"] = (8,5)
    plt.hist(prehist('Age')[1], bins=[18, 25, 30, 35, 45, 60], 
         weights=np.ones(len(prehist('Age')[1])) / len(prehist('Age')[1]), alpha=0.7, label='no', color='r')
    plt.hist(prehist('Age')[0], bins=[18, 25, 30, 35, 45, 60], 
         weights=np.ones(len(prehist('Age')[0])) / len(prehist('Age')[0]),alpha=0.6, label='yes', color='b')
    plt.title("Age distribution over purchased status", fontsize=14)

    # Create a helper function for the age buckets
    def age_group(df) :
        
        if (df['Age'] >= 18) & (df['Age'] <= 25 ) :
            return "18-25"
        elif (df['Age'] > 25) & (df['Age'] <= 30 ) :
            return "25-30"
        elif (df['Age'] > 30) & (df['Age'] <= 35 ) :
            return "30-35"
        elif (df['Age'] > 35) & (df['Age'] <= 45 ) :
            return "35-45"
        elif df['Age'] > 45 :
            return "45-60"   
        
    # Create the age buckets from the age of the users
    df["age_group"] = df.apply(lambda y:age_group(y), axis = 1)

    # Create a histogram of the estimated salalies of the users over the two classes of the target variable

    plt.rcParams["figure.figsize"] = (8,5)
    plt.hist(prehist('EstimatedSalary')[1], bins=[15000, 25000, 35000, 45000, 55000, 65000, 85000, 100000, 120000,150000], 
            weights=np.ones(len(prehist('EstimatedSalary')[1])) / len(prehist('EstimatedSalary')[1]), alpha=0.7, label='no', color='r')
    plt.hist(prehist('EstimatedSalary')[0], bins=[15000, 25000, 35000, 45000, 55000, 65000, 85000, 100000, 120000, 150000], 
            weights=np.ones(len(prehist('EstimatedSalary')[0])) / len(prehist('EstimatedSalary')[0]),alpha=0.6, label='yes', color='b')

    # Create a helper function for the salary buckets
    def salary_group(df) :
        
        if (df['EstimatedSalary'] >= 15000) & (df['EstimatedSalary'] <= 25000 ) :
            return "15000-25000"
        elif (df['EstimatedSalary'] > 25000) & (df['EstimatedSalary'] <= 35000 ) :
            return "25000-35000"
        elif (df['EstimatedSalary'] > 35000) & (df['EstimatedSalary'] <= 45000 ) :
            return "35000-45000"
        elif (df['EstimatedSalary'] > 45000) & (df['EstimatedSalary'] <= 55000) :
            return "45000-55000"
        elif (df['EstimatedSalary'] > 55000) & (df['EstimatedSalary'] <= 65000) :
            return "55000-65000"
        elif (df['EstimatedSalary'] > 65000) & (df['EstimatedSalary'] <= 85000) :
            return "65000-85000"
        elif (df['EstimatedSalary'] > 85000) & (df['EstimatedSalary'] <= 100000) :
            return "85000-100000"
        elif (df['EstimatedSalary'] > 100000) & (df['EstimatedSalary'] <= 120000) :
            return "100000-120000"
        elif (df['EstimatedSalary'] > 120000) & (df['EstimatedSalary'] <= 150000) :
            return "120000-150000"
        
    # Create the salary buckets from the estimated salary of the users
    df["salary_group"] = df.apply(lambda y:salary_group(y), axis = 1)


    # Find the gender distribution in each classes of the target variable
    lab_0 = df["Gender"][df['Purchased'] == 0].value_counts().keys().tolist()
    val_0 = df["Gender"][df['Purchased'] == 0].value_counts().values.tolist()
    lab_1 = df["Gender"][df['Purchased'] == 1].value_counts().keys().tolist()
    val_1 = df["Gender"][df['Purchased'] == 1].value_counts().values.tolist()

    fig, axarr = plt.subplots(1, 2, figsize=(12, 5))
    # Crate a pie chart for the gender distribution of the Not-Purchased class
    axarr[0].pie(val_0, labels=lab_0, colors=['red','green'], autopct='%1.1f%%')
    axarr[0].set_title("Gender distribution in Not-Purchased")

    # Crate a pie chart for the gender distribution of the Purchased class
    axarr[1].pie(val_1, labels=lab_1, colors=['red','green'], autopct='%1.1f%%')
    axarr[1].set_title("Gender distribution in Purchased")


    df.head(2) # Have a look on the modified train set

    # Select age_group and salary_group instead of Age and EstimatedSalary 
    df1 = df[['UserID', 'Gender', 'age_group', 'salary_group', 'Purchased']] 

    # Create dummy variables for the each busckts of the age_group and salary_group variables
    df1 = pd.get_dummies(df1, drop_first=True)

    # Calculate the correlation matrix among the modified explanatory variables

    data_cor = df1[[ 'Gender_Male', 'age_group_25-30',
        'age_group_30-35', 'age_group_35-45', 'age_group_45-60',
        'salary_group_120000-150000', 'salary_group_15000-25000',
        'salary_group_25000-35000', 'salary_group_35000-45000',
        'salary_group_45000-55000', 'salary_group_55000-65000',
        'salary_group_65000-85000', 'salary_group_85000-100000']]

    corrmat = data_cor.corr()

    # Plot the correlation among the modified explanatory variables
    f, ax = plt.subplots(figsize =(9, 8)) 
    sns.heatmap(corrmat, ax = ax, cmap ="YlGnBu", linewidths = 0.1)

    train = df1 # Rename the modified train set
    train.shape # Recheck the size of the train set

    #Feature creation for test and the validation data
    valid["age_group"] = valid.apply(lambda y:age_group(y), axis = 1) # create age buckets for the validation set
    test["age_group"] = test.apply(lambda y:age_group(y), axis = 1) # create age buckets for the test set

    valid["salary_group"] = valid.apply(lambda y:salary_group(y), axis = 1) # Create salary buckets for the validation set
    test["salary_group"] = test.apply(lambda y:salary_group(y), axis = 1) # Create salary buckets for the test set

    valid.nunique()
    test.nunique()

    # Select age_group and salary_group instead of Age and Estimated Salary 
    valid = valid[['UserID', 'Gender', 'age_group', 'salary_group', 'Purchased']]  
    test = test[['UserID', 'Gender', 'age_group', 'salary_group', 'Purchased']]  

    # Create dummy variables for the each busckts of the age_group and salary_group variables
    valid = pd.get_dummies(valid, drop_first=True) 
    test = pd.get_dummies(test, drop_first=True)

    # Make a list of all the vraibles needed for modeling
    label = 'Purchased'
    id_col = 'UserID'

    features = ['Gender_Male', 'age_group_25-30',
       'age_group_30-35', 'age_group_35-45', 'age_group_45-60',
       'salary_group_120000-150000', 'salary_group_15000-25000',
       'salary_group_25000-35000', 'salary_group_35000-45000',
       'salary_group_45000-55000', 'salary_group_55000-65000',
       'salary_group_65000-85000', 'salary_group_85000-100000']

    # Separte the explanatory variables and the target variable in train and validation set
    X_train = train[features]
    y_train = train[label]
    X_valid = valid[features]
    y_valid = valid[label] 

    X_valid.shape


    model = RandomForestClassifier() # Define the classifier 
    model.fit(X_train, y_train) # Fit the slected classification mlodel

    # save the model
    pkl.dump(model, open(r"output/model.pickle", 'wb'))

    # load the model form pickle file
    model = pkl.load(open(r"output/model.pickle", 'rb'))

    predicted_labels_valid = model.predict(X_valid) # Predict the target classes for the validation set

    print(predicted_labels_valid)
    # Calculate the confusion matrix of the validation set prediction
    cm = confusion_matrix(y_valid, predicted_labels_valid)




    # Helper function for plotting the confusion matrix

    def plot_confusion_matrix(cm, classes, normalize=False,
                            title='Confusion matrix',
                            cmap=plt.cm.Blues):

        print("xxxxxxxxxxxxxxxx")
        """
        This function prints and plots the confusion matrix.
        Normalization can be applied by setting `normalize=True`.
        """
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            print("Normalized confusion matrix")
        else:
            print('Confusion matrix, without normalization')

        print(cm)

        plt.imshow(cm, interpolation='nearest', cmap=cmap)
        plt.title(title)
        plt.colorbar()
        plt.figure(figsize=(3,4))
        plt.figure(figsize=(5,5))
        tick_marks = np.arange(len(classes))
        plt.xticks(tick_marks, classes, rotation=45)
        plt.yticks(tick_marks, classes)

        fmt = '.2f' if normalize else 'd'
        thresh = cm.max() / 2.
        for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
            plt.text(j, i, format(cm[i, j], fmt),
                    horizontalalignment="center",
                    color="white" if cm[i, j] > thresh else "black")

        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        plt.tight_layout()


 
    # Make a beautiful plot of the confusion matrix for the validation set prediction
    print("yyyyyyyyyyyyyyyyyy")
    plt.rcParams["figure.figsize"] = [4,4]
    classes = [0,1]

    #classes,
    fig = plot_confusion_matrix(cm, classes,
                            normalize=False,
                            title='Confusion matrix, without normalization',
                            cmap=plt.cm.Blues)

    print(recall_score(y_valid, predicted_labels_valid) )# Calculate the recall of the validation set prediction

    print(precision_score(y_valid, predicted_labels_valid)) # Calculate the precision of the validation set prediction

    print(f1_score(y_valid, predicted_labels_valid) )# Calculate the f1_score of the validation set prediction

    print(accuracy_score(y_valid, predicted_labels_valid)) # Calculate the accuracy of the validation set prediction


    #Precision Recall Curve

    # predict probabilities for the validation data
    yhat = model.predict_proba(X_valid)

    # keep probabilities for the positive outcome only
    yhat = yhat[:, 1]

    # calculate the precision-recall curve parameters
    precision, recall, thresholds = precision_recall_curve(y_valid, yhat)

    # convert to f score
    fscore = (2 * precision * recall) / (precision + recall)

    # locate the index of the largest f score
    ix = argmax(fscore)
    print('Best Threshold=%f, F-Score=%.3f' % (thresholds[ix], fscore[ix]))
    print('Best Threshold=%f, Precsion=%.3f' % (thresholds[ix], precision[ix]))
    print('Best Threshold=%f, Recall=%.3f' % (thresholds[ix], recall[ix]))

    # plot the precision-recall curve for the model
    random_guess = len(y_valid[y_valid==1]) / len(y_valid)
    plt.plot([0,1], [random_guess,random_guess], linestyle='--', label='random_guess')
    plt.plot(recall, precision, marker='.', label='Random Forest')
    plt.scatter(recall[ix], precision[ix], marker='o', color='black', label='Best')

    # axis labels
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.legend()
    # show the plot
    plt.show()


    #Test set Prediction
    test.shape

    train.shape

    c1 = train.columns
    c2 = test.columns
    cols =  [item for item in c1 if not item in c2]
    for i in cols:
        test[i] = 0
    
    print(test.shape)

    # Separte the explanatory variables and the target variable in the test set
    X_test = test[features]
    y_test = test[label]

    predicted_labels_test_with_threshold = (model.predict_proba(X_test)[:,1]>=0.332714).astype(int)

    predicted_labels_test_with_threshold

    cm_test = confusion_matrix(y_test, predicted_labels_test_with_threshold)

    # Make a beautiful plot of the confusion matrix for the test set prediction

    plt.rcParams["figure.figsize"] = [4,4]
    classes = [0,1]

    #classes,ß
    fig = plot_confusion_matrix(cm_test, classes,
                            normalize=False,
                            title='Confusion matrix, without normalization',
                            cmap=plt.cm.Blues)

    print(recall_score(y_test, predicted_labels_test_with_threshold)) # Calculate the recall of the test set prediction
    print(precision_score(y_test, predicted_labels_test_with_threshold)) # Calculate the precision of the test set prediction
    print(f1_score(y_test, predicted_labels_test_with_threshold)) # Calculate the f1_score of the test set prediction
    print(accuracy_score(y_test, predicted_labels_test_with_threshold)) # Calculate the accuracy of the test set prediction
