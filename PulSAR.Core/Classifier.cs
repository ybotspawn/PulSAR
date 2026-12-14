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

    public Classifier (String modelPath = "/Users/mattwood/repos/git/ybotspawn/PulSAR/PulSAR.models/", DebugId debugId = DebugId.VERBOSE)
    {
        ConsoleExtensions.controlDebugId = DebugId.ERROR;
        model_path = modelPath;
    }

    public void SetDebugMode(DebugId debugId)
    {
        ConsoleExtensions.controlDebugId = debugId;
    }

    public void ReplaceText()
    {
        System.Console.WriteDebugLine($"Replace Text Called: {clean}", DebugId.VERBOSE);

        replacedText = clean;
        foreach ( var n in names )
        {
            int length = n.EndIndex.Value - n.StartIndex.Value;
            replacedText = replacedText.Remove(n.StartIndex.Value, length).Insert(n.StartIndex.Value, new string('*', length));
            System.Console.WriteDebugLine($"Iterating a replacement text operation {replacedText}", DebugId.VERBOSE);
        }
        System.Console.WriteDebugLine($"Completed full iteration of named replacements operation {replacedText}", DebugId.VERBOSE);
    }

    public void ClassifyText(String text)
    {
        System.Console.WriteDebugLine($"Classifier initialized with text: {clean}", DebugId.INFO);
        clean = text.CleanText();
        names = ExecuteInferenceSession(clean);
        // EnumerateNames(names, clean);
        foreach (var n in names)
        {
            System.Console.WriteDebugLine($"Full proper name: {n.ProperNameString()} --- Start: {n.StartIndex} -> {n.EndIndex}", DebugId.INFO);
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
        System.Console.WriteDebugLine("Words", DebugId.VERBOSE);
        foreach (var w in words)
        {
            if (w.bestLabel.label == LabelId.BPER)
            {
                System.Console.WriteDebugLine($"\t{w.wordBuilder.ToString()} --- {(LabelId)w.bestLabel.label} --- {w.bestLabel.probability} --- Start: {w.startIndex} -> {w.endIndex}", DebugId.VERBOSE);
                documentOrderedNames.Add(new Name()
                {
                    properNames = new List<Word>(){ w }
                });
            }
            else if (w.bestLabel.label == LabelId.IPER)
            {
                System.Console.WriteDebugLine($"\t{w.wordBuilder.ToString()} --- {(LabelId)w.bestLabel.label} --- {w.bestLabel.probability} --- Start: {w.startIndex} -> {w.endIndex}", DebugId.VERBOSE);
                documentOrderedNames.Last()?.properNames.Add(w);
            }
        }

        return documentOrderedNames;
    }
}