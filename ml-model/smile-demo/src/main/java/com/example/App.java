package com.example;

import com.example.features.FeatureExtractor;
import com.example.ml.DocumentClassifier;
import com.example.ml.DocumentType;
import com.example.model.ModelStore;
import smile.classification.DecisionTree;

import java.io.File;

public class App {

    private static final String MODEL_PATH = "document.model";

    public static void main(String[] args) throws Exception {

        File modelFile = new File(MODEL_PATH);
        if (!modelFile.exists()) {
            System.err.println("Model not found! Run the OfflineTrainer first.");
            System.exit(1);
        }

        DecisionTree model = ModelStore.load(MODEL_PATH);
        DocumentClassifier classifier = new DocumentClassifier(model);

        String ocr = "Aadhaar Card: 1234 5678 9012. Government of India.";
        double[] features = FeatureExtractor.extractFromText(ocr);
        DocumentType type = classifier.classify(features);

        System.out.println("Quick Test Result: " + type);
    }
}
