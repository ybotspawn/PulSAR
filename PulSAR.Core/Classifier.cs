namespace PulSAR.Core;

using System;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.Tokenizers;
using PulSAR.Core.Extensions;

public class Classifier
{
    private static string model_path = "/Users/mattwood/repos/git/ybotspawn/PulSAR/PulSAR.models/";
    private string clean =  "";
    private string replacedText =  "";
    private List<Name> names = new List<Name>();

    public Classifier (String modelPath = "/Users/mattwood/repos/git/ybotspawn/PulSAR/PulSAR.models/", TextOutputId controlOutputId = TextOutputId.NORMAL)
    {
        ConsoleExtensions.controlDebugId = controlOutputId;
        model_path = modelPath;
    }

    public void SetDebugMode(TextOutputId controlOutputId)
    {
        ConsoleExtensions.controlDebugId = controlOutputId;
    }

    public void ReplaceText()
    {
        System.Console.WriteOutput($"Replace Text Called: {clean}", TextOutputId.VERBOSE);

        replacedText = clean;
        foreach ( var n in names )
        {
            int length = n.EndIndex.Value - n.StartIndex.Value;
            replacedText = replacedText.Remove(n.StartIndex.Value, length).Insert(n.StartIndex.Value, new string('*', length));
            System.Console.WriteOutput($"Iterating a replacement text operation {replacedText}", TextOutputId.VERBOSE);
        }
        System.Console.WriteOutput($"Completed full iteration of named replacements operation:\n\t Original Text: {clean}\n\t Replaced Text: {replacedText}");
    }

    public void ClassifyText(String text)
    {
        System.Console.WriteOutput($"Classifier initialized with text: {clean}", TextOutputId.INFO);
        clean = text.CleanText();
        names = ExecuteInferenceSession(clean);
        foreach (var n in names)
        {
            System.Console.WriteOutput($"Full proper name: {n.ProperNameString()} --- Start: {n.StartIndex} -> {n.EndIndex}", TextOutputId.INFO);
        }
    }

    private List<Name>  ExecuteInferenceSession(string text)
    {
        // Create the tokenizer 
        var tokenizer = BertTokenizer.Create($"{model_path}vocab.txt", new BertOptions
        {
            LowerCaseBeforeTokenization = false
        });

        // Take our text and tokenize and encode them --- Encoding returns both the token and its text value.  It doesn't include the CLS/SEP which we need to add later
        var tokens = tokenizer.EncodeToTokens(clean, out var normalized);

        // [Issue] - Create a mechanism to chunk the inputs so we never bust the limit of our proposed model 510
        int actualTokenCount = tokens.Count + 2;                    // + [CLS] + [SEP]; must be <= 512
        long[] inputIds      = new long[actualTokenCount];  
        long[] attentionMask = new long[actualTokenCount];
        long[] tokenTypeIds  = new long[actualTokenCount];          // all 0 = one sentence

        // Map our tokens to the actual inputIDs from vocab - this lets us identify our targets for redaction later
        inputIds[0] = tokenizer.ClassificationTokenId;          // [CLS], id 101
        for (int i = 0; i < tokens.Count; i++)
            inputIds[i + 1] = tokens[i].Id; // inputIds is assigned the correct token id.  Later inputIds is used to create a tensor
        inputIds[actualTokenCount - 1] = tokenizer.SeparatorTokenId;           // [SEP], id 102

        // For each token in tokens assign an attentionMask of 1 (Real token) or 0 if its just padding
        for (int i = 0; i < actualTokenCount; i++)
            attentionMask[i] = 1;                    // 1 = real token, 0 = padding

        // Create the tensor values for our inputs to the model
        // build the shape of the tensor in this case 1 x tokenCount aka 'actualTokenCount'
        long[] shape = { 1, actualTokenCount };
        // Creating the tensor based on the values of the array sizing above, which in turn is derived from the data provided to us (clean text)
        using var idsValue  = OrtValue.CreateTensorValueFromMemory(inputIds, shape);
        using var maskValue = OrtValue.CreateTensorValueFromMemory(attentionMask, shape);
        using var typeValue = OrtValue.CreateTensorValueFromMemory(tokenTypeIds, shape);

        // Dictionary of tensorValues
        var inputs = new Dictionary<string, OrtValue>
        {
            ["input_ids"]      = idsValue,
            ["attention_mask"] = maskValue,
            ["token_type_ids"] = typeValue,
        };
        
        // Build the inference session
        // using var session = new InferenceSession($"{model_path}model.onnx");  // create once and reuse in real code
        using var session = new InferenceSession($"{model_path}model.onnx");  // create once and reuse in real code
    
        // Basic empty run options - why just because we might do stuff with it later
        using var runOptions = new RunOptions();
        // Get the results of the inference session with our inputs and session Outputnames
        using var results = session.Run(runOptions, inputs, session.OutputNames);

        // Logits show the scoring before we characterize them as an actual percentage
        ReadOnlySpan<float> logits = results[0].GetTensorDataAsSpan<float>();

        List<Word> extensionWords = tokenizer.GetWords(actualTokenCount, logits, tokens);
        return PopulateNames(extensionWords);
    }

    private static List<Name> PopulateNames(List<Word> words)
    {
        List<Name> documentOrderedNames = new List<Name>();
        System.Console.WriteOutput("Words", TextOutputId.VERBOSE);
        foreach (var w in words)
        {
            if (w.bestLabel.label == LabelId.BPER)
            {
                System.Console.WriteOutput($"\t{w.wordBuilder.ToString()} --- {(LabelId)w.bestLabel.label} --- {w.bestLabel.probability} --- Start: {w.startIndex} -> {w.endIndex}", TextOutputId.VERBOSE);
                documentOrderedNames.Add(new Name()
                {
                    properNames = new List<Word>(){ w }
                });
            }
            else if (w.bestLabel.label == LabelId.IPER)
            {
                System.Console.WriteOutput($"\t{w.wordBuilder.ToString()} --- {(LabelId)w.bestLabel.label} --- {w.bestLabel.probability} --- Start: {w.startIndex} -> {w.endIndex}", TextOutputId.VERBOSE);
                documentOrderedNames.Last()?.properNames.Add(w);
            }
        }

        return documentOrderedNames;
    }
}