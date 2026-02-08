package com.example.ml;

import com.example.ml.DocumentTrainer;
import com.example.ml.DocumentType;
import com.example.model.ModelStore;
import smile.classification.DecisionTree;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Scanner;

/**
 * Enhanced OfflineTrainer: Reads real feature data from training_data.csv
 * instead of using hardcoded mock data.
 */
public class OfflineTrainer {

    private static final String CSV_PATH = "../training_data.csv";
    private static final String MODEL_PATH = "document.model";

    public static void main(String[] args) throws Exception {
        System.out.println("Starting Real Offline Training from CSV...");

        File csvFile = new File(CSV_PATH);
        if (!csvFile.exists()) {
            System.err.println("Error: " + CSV_PATH + " not found. Run dataset_generator.py first.");
            System.exit(1);
        }

        List<double[]> featureList = new ArrayList<>();
        List<Integer> labelList = new ArrayList<>();

        try (Scanner scanner = new Scanner(csvFile)) {
            // Skip header
            if (scanner.hasNextLine()) {
                scanner.nextLine();
            }

            while (scanner.hasNextLine()) {
                String line = scanner.nextLine();
                String[] values = line.split(",");
                if (values.length < 8) continue;

                double[] features = new double[7];
                for (int i = 0; i < 7; i++) {
                    features[i] = Double.parseDouble(values[i]);
                }
                int label = Integer.parseInt(values[7]);

                featureList.add(features);
                labelList.add(label);
            }
        }

        if (featureList.isEmpty()) {
            System.err.println("Error: No data found in CSV.");
            System.exit(1);
        }

        double[][] X = featureList.toArray(new double[0][0]);
        int[] y = labelList.stream().mapToInt(i -> i).toArray();

        System.out.println("Loaded " + y.length + " samples from CSV.");

        // Train using the updated trainer
        DecisionTree model = DocumentTrainer.train(X, y);
        ModelStore.save(model, MODEL_PATH);

        System.out.println("Training Complete! Artifact created at: " + new File(MODEL_PATH).getAbsolutePath());
    }
}
