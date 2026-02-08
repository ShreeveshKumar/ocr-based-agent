package com.example.features;

import java.util.regex.Pattern;

public class FeatureExtractor {

    private static final Pattern PAN_PATTERN = Pattern.compile("[A-Z]{5}[0-9]{4}[A-Z]");
    private static final Pattern AADHAAR_PATTERN = Pattern.compile("\\d{12}");

    public static double[] extractFromText(String text) {

        String digits = text.replaceAll("\\D", "");
        int digitCount = digits.length();

        // 12-digit Aadhaar pattern
        int hasAadhaarPattern = AADHAAR_PATTERN.matcher(digits).find() ? 1 : 0;
        
        // PAN pattern: 5 letters, 4 digits, 1 letter
        int hasPanPattern = PAN_PATTERN.matcher(text).find() ? 1 : 0;

        int hasGovt = text.toLowerCase().contains("government") ? 1 : 0;
        int hasIndia = text.toLowerCase().contains("india") ? 1 : 0;
        int hasLicense = text.toLowerCase().contains("driving") ? 1 : 0;
        int hasPassport = text.toLowerCase().contains("passport") ? 1 : 0;

        return new double[]{
            digitCount,
            hasAadhaarPattern,
            hasPanPattern,
            hasGovt,
            hasIndia,
            hasLicense,
            hasPassport
        };
    }
}
