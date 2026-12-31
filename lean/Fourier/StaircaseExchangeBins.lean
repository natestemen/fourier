import Fourier.StaircaseExchangeSchedule

/-!
# Extreme keys and the exact virtual call list

Middle ties are horizontal against vertical. All slots in the low
extreme form one horizontal tie. All slots in the high extreme form
one vertical tie. In the secondary sweep every key is a middle key.
-/

namespace Fourier.Staircase.Exchange
open Secondary Contents

def middle (i : ℕ) : Bin := ⟨[i],false,true⟩

def below (v z s : ℕ) := (List.range s).filter fun i => z ≤ Reading.V v i
def rest (v z s : ℕ) := (List.range s).filter fun i => ¬z ≤ Reading.V v i
def interior (v z s : ℕ) := (rest v z s).filter fun i => ¬z ≤ Reading.H i
def above (v z s : ℕ) := (rest v z s).filter fun i => z ≤ Reading.H i

def low (v z s : ℕ) : Bin := ⟨below v z s,false,false⟩
def high (v z s : ℕ) : Bin := ⟨above v z s,true,true⟩

def secondary (s : ℕ) := (List.range s).map middle
def primary (v z s : ℕ) :=
  low v z s :: (interior v z s).map middle ++ [high v z s]

theorem ordered_partition {l : List ℕ} (ord : l.Pairwise (· < ·)) (p : ℕ → Prop)
    [DecidablePred p] (down : ∀ i j, i < j → p j → p i) :
    l.filter (fun i => p i) ++ l.filter (fun i => ¬p i) = l := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    obtain ⟨top,tail⟩ := List.pairwise_cons.mp ord
    by_cases hi : p i
    · simpa [hi] using congrArg (List.cons i) (ih tail)
    · have none (j : ℕ) (hj : j ∈ l) : ¬p j := mt (down i j (top j hj)) hi
      have a : l.filter (fun j => p j) = [] :=
        List.filter_eq_nil_iff.mpr (by simpa using none)
      simpa [hi,a] using congrArg (List.cons i) (ih tail)

theorem mid_keys (l : List ℕ) : keys (l.map middle) = l := by
  induction l with
  | nil => rfl
  | cons a l ih => exact congrArg (List.cons a) ih

variable (v z s j : ℕ)

theorem primary_keys : keys (primary v z s) = List.range s := by
  have fst : below v z s ++ rest v z s = List.range s := by
    apply ordered_partition List.pairwise_lt_range
    intro i k lt h
    exact h.trans (Nat.div_le_div_left
      (Nat.pow_le_pow_right (by decide : 0 < 2) lt.le)
      (Nat.pow_pos (by decide : 0 < 2)))
  have snd : interior v z s ++ above v z s = rest v z s := by
    have ord : (rest v z s).Pairwise (· < ·) := List.pairwise_lt_range.filter _
    have h := ordered_partition ord (fun i => ¬z ≤ Reading.H i)
      (fun _ _ lt p q => p (q.trans (Nat.pow_le_pow_right (by decide : 0 < 2) lt.le)))
    simpa [interior,above] using h
  change keys ([low v z s] ++ (interior v z s).map middle ++ [high v z s]) = _
  have app (xs ys : List Bin) : keys (xs ++ ys) = keys xs ++ keys ys := List.flatMap_append
  rw [app,app,mid_keys,List.append_assoc]
  simpa [keys,low,high,snd] using fst

theorem independent_extremes {v z i : ℕ} (small : v < z^2)
    (l : z ≤ Reading.V v i) (h : z ≤ Reading.H i) : False := by
  rw [pow_two] at small
  exact small.not_ge ((Nat.mul_le_mul h l).trans (Reading.intersections v le_rfl))

theorem mem_high {v z s i : ℕ} (small : v < z^2) :
    i ∈ above v z s ↔ i < s ∧ z ≤ Reading.H i := by
  simp only [above,rest,List.mem_filter,List.mem_range,decide_eq_true_eq]
  exact ⟨fun h => ⟨h.1.1,h.2⟩,fun h =>
    ⟨⟨h.1,fun l => independent_extremes small l h.2⟩,h.2⟩⟩

theorem secondary_keys : keys (secondary s) = List.range s := mid_keys _

theorem primary_trace :
    Route (initial false s j) (sweep (primary v z s) j) (initial true s j) :=
  sweep_route _ (primary_keys v z s)

theorem secondary_trace :
    Route (initial false s j) (sweep (secondary s) j) (initial true s j) :=
  sweep_route _ (secondary_keys s)

private theorem no_ties (l : List ℕ) :
    (l.map middle).filter (fun b => b.left == b.right) = [] := by
  induction l <;> simp_all [middle]

theorem no_secondary : exceptions (sweep (secondary s) j) = [] := by
  have h := sweep_exceptions (bs := secondary s) j
  rw [secondary,no_ties,List.map_nil] at h
  exact List.map_eq_nil_iff.mp h

theorem two_primary :
    (exceptions (sweep (primary v z s) j)).map exception =
      [(rows false (List.range j) (below v z s),rows true (List.range j) (below v z s),
        false,false),
       (rows false (List.range j) (above v z s),rows true (List.range j) (above v z s),
        true,true)] := by
  rw [sweep_exceptions,primary,List.filter_append,List.filter_cons,no_ties]
  rfl

end Fourier.Staircase.Exchange
