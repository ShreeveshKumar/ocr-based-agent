package com.example.model;

import smile.classification.DecisionTree;

import java.io.*;

public class ModelStore {

    public static void save(DecisionTree model, String path) throws IOException {
        try (ObjectOutputStream out =
                     new ObjectOutputStream(new FileOutputStream(path))) {
            out.writeObject(model);
        }
    }

    public static DecisionTree load(String path)
            throws IOException, ClassNotFoundException {
        try (ObjectInputStream in =
                     new ObjectInputStream(new FileInputStream(path))) {
            return (DecisionTree) in.readObject();
        }
    }
}
