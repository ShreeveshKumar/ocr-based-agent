package com.example.cli;

import com.example.features.FeatureExtractor;
import com.example.ml.DocumentClassifier;
import com.example.model.ModelStore;
import smile.classification.DecisionTree;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.io.File;
import java.util.Map;
import java.util.HashMap;

public class ClassifierCLI {

    public static void main(String[] args) {
        if (args.length < 2) {
            System.err.println("Usage: java -cp ... com.example.cli.ClassifierCLI <input.json> <output.json>");
            System.exit(1);
        }

        try {
            ObjectMapper mapper = new ObjectMapper();

            // 1. Read input JSON
            File inputFile = new File(args[0]);
            if (!inputFile.exists()) {
                System.err.println("Input file not found: " + args[0]);
                System.exit(1);
            }
            
            Map<String, String> input = mapper.readValue(inputFile, Map.class);
            String text = input.get("text");
            if (text == null) {
                text = "";
            }

            // 2. Load model
            File modelFile = new File("document.model");
            if (!modelFile.exists()) {
                System.err.println("Model file 'document.model' not found. Run training first.");
                System.exit(1);
            }
            DecisionTree model = ModelStore.load("document.model");

            // 3. Predict
            DocumentClassifier classifier = new DocumentClassifier(model);
            double[] features = FeatureExtractor.extractFromText(text);
            String result = classifier.classify(features).name();

            // 4. Write output JSON
            Map<String, String> output = new HashMap<>();
            output.put("documentType", result);
            mapper.writeValue(new File(args[1]), output);

            System.out.println("Classification successful. Result written to " + args[1]);

        } catch (Exception e) {
            System.err.println("Error during classification: " + e.getMessage());
            e.printStackTrace();
            System.exit(1);
        }
    }
}
