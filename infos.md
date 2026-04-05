Description

Predicting missing links in an actor co-occurrence network

Edges have been deleted at random from a graph. Your mission is to accurately reconstruct the initial network using both graph-theoretical and node feature information.

In this competition, we define an actor network where nodes represent actors and edges between two nodes stand for co-occurrence on the same Wikipedia page. This is a proxy for their joint participation in the same movie, for their personal relation, for their level of fame, etc.

In addition to the graph structure, each node (i.e., actor) is also associated with textual information processed from its Wikipedia page, from which some keywords were extracted. Only the processed features are available here.

Your goal is to utilize information from both the underlying actor network and the processed Wikipedia description in order to accurately predict missing edges.



train.txt - the training set, which consists in 10k labeled node pairs (1 if there is an edge between the two nodes, 0 else). Non-edges (with label 0) were randomly added, they are not part of the original graph. There is one pair and label per row, written as: source node ID, target node ID, and 1 or 0. The IDs match the papers in the node_information.csv file (see below).

test.txt - the test set with 3498 node pairs. There is one pair per row, as: source node ID, target node ID. You need to predict if these node pairs were edges in the original graph (label 1), or not (0).

node_information.csv - 932 features for each node (e.g. actor), representing an encoding of the textual information of each actor's wikipedia page. The first column denotes the node index, there is no headers.

random_submission.csv - a sample submission file in the correct format, with headers "ID" (just to comply with Kaggle format, count from 0 to 3498) and "Predictions" (edge label, 0 or 1).




Grading will be on 100 points total. Each team should deliver:

    a submission on the competition Kaggle webpage. 30 points will be allocated based on raw performance only, provided that the results are reproducible. That is, using only your code and the data provided on the competition page, we should be able to train your final model and use it to generate the predictions you submitted for scoring.
    a zipped folder including:

            a report as a .pdf file (see details below). Should be 3 pages in length, cover page excluded. Please ensure that both your real name(s) and the name of your Kaggle team appear on the cover page.
            a folder named "code" containing all the scripts needed to reproduce your submission.

The 3-page report should include the following sections (in that order):

    feature engineering (30 points). Regardless of the performance achieved, intended to reward the research efforts, creativity and rigor put into feature engineering. Best submissions will capture both textual, graph-theoretical, and meta information available in the node_information.csv file. You are expected to:

            explain the motivation and intuition behind each feature. How did you come up with the feature (e.g., research paper)? What is it intended to capture?
            rigorously report your experiments about the impact of various combinations of features on predictive performance, and, depending on the classifier, how you tackled the task of feature selection.

    model tuning and comparison (30 points). Best submissions will:

            compare multiple models and approaches (e.g., SVM, Random Forest, GNNs),
            for each classifier, explain the procedure that was followed to tackle parameter tuning and prevent overfitting.

Report and code completeness, organization and readability will be worth 10 points. Best submissions will (1) clearly deliver the solution, providing detailed explanations of each step, (2) provide clear, well organized and commented code, (3) refer to research papers.

Finally, note that the testing set has been randomly partitioned into public and private. Scores on the leaderboard are based on the public set, but final scores (based on which grading will be performed) will be computed on the private set. This removes any incentive for overfitting the testing set.