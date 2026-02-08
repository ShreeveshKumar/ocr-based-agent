package com.example.ml;

import smile.classification.DecisionTree;
import smile.classification.DecisionTree.SplitRule;

public class DocumentTrainer {

    public static DecisionTree train(double[][] X, int[] y) {
        // Correct parameter order for Smile 1.5.3: (X, y, maxNodes, rule)
        // maxNodes set to 200 for a robust tree
        return new DecisionTree(
                X,
                y,
                200,
                SplitRule.GINI
        );
    }
}
