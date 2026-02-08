package com.example.ml;

import smile.classification.DecisionTree;

public class DocumentClassifier {

    private final DecisionTree model;

    public DocumentClassifier(DecisionTree model) {
        this.model = model;
    }

    public DocumentType classify(double[] features) {
        int label = model.predict(features);
        if (label >= 0 && label < DocumentType.values().length) {
            return DocumentType.values()[label];
        }
        return DocumentType.UNKNOWN;
    }
}
