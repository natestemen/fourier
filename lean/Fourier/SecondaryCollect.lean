import Fourier.SecondaryStage

/-!
# Stable collection of all bands of a given index

Each stage peels one column off the chunk-by-band array. It first
peels the remaining chunks, then crosses their selected column over
the higher bands of the first chunk. No crossing changes orientation
within a stage. The code uses only public slot names.
-/

namespace Fourier.Secondary

def row (d : Bool) (c : ℕ) (ks : List ℕ) := ks.map (Slot.mk d c)
def group (d : Bool) (cs : List ℕ) (i : ℕ) := cs.map fun c => Slot.mk d c i
def rows (d : Bool) (cs ks : List ℕ) := cs.flatMap fun c => row d c ks
def groups (d : Bool) (cs ks : List ℕ) := ks.flatMap (group d cs)

variable (d : Bool) (i : ℕ) (ks cs : List ℕ)

@[simp] theorem row_length (c : ℕ) : (row d c ks).length = ks.length := List.length_map _
@[simp] theorem group_length : (group d cs i).length = cs.length := List.length_map _
@[simp] theorem rows_length : (rows d cs ks).length = cs.length * ks.length := by
  induction cs with
  | nil => simp [rows]
  | cons c cs ih =>
    rw [show rows d (c :: cs) ks = row d c ks ++ rows d cs ks by rfl]
    simp [ih,Nat.succ_mul,Nat.add_comm]

@[simp] theorem rows_empty : rows d cs [] = [] := by simp [rows,row]

def peel : List ℕ → List Move
  | [] => []
  | c :: rest =>
    (peel rest).map (Move.shift (row d c (i :: ks))) ++
    (cross (row d c ks) (group d rest i)).map (Move.shift [⟨d,c,i⟩])

theorem peel_trace :
    Trace (rows d cs (i :: ks)) (peel d i ks cs) (group d cs i ++ rows d cs ks) := by
  induction cs with
  | nil => exact .nil _
  | cons c cs ih =>
    rw [peel]
    apply (ih.before (row d c (i :: ks))).append
    have t := ((cross_trace (row d c ks) (group d cs i)).after (rows d cs ks)).before [⟨d,c,i⟩]
    simpa only [row,rows,group,List.flatMap_cons,List.map_cons,List.cons_append,
      List.append_assoc,List.nil_append] using t

theorem peel_mem {m : Move} (h : m ∈ peel d i ks cs) :
    m.x.band ∈ ks ∧ m.y.band = i := by
  induction cs generalizing m with
  | nil => simp [peel] at h
  | cons c cs ih =>
    rw [peel,List.mem_append] at h
    rcases h with h|h
    · obtain ⟨a,ha,rfl⟩ := List.mem_map.mp h
      exact ih (m := a) ha
    · obtain ⟨a,ha,rfl⟩ := List.mem_map.mp h
      obtain ⟨hx,hy⟩ := cross_mem ha
      obtain ⟨b,hb,he⟩ := List.mem_map.mp hx
      obtain ⟨c',_,he'⟩ := List.mem_map.mp hy
      change a.x.band ∈ ks ∧ a.y.band = i
      rw [← he,← he']
      exact ⟨hb,rfl⟩

def collectStage : Stage := ⟨fun x => decide (i < x.band),peel d i ks cs⟩

theorem peel_sweep (lt : ∀ j ∈ ks, i < j) :
    Sweep (rows d cs (i :: ks)) [collectStage d i ks cs] (group d cs i ++ rows d cs ks) := by
  refine Sweep.single _ (peel_trace d i ks cs) (fun m hm => ?_)
  obtain ⟨hx,hy⟩ := peel_mem d i ks cs hm
  right
  exact ⟨by simp [collectStage,hy],decide_eq_true (lt _ hx),Or.inl (hy ▸ lt _ hx)⟩

def collect (d : Bool) (cs : List ℕ) : List ℕ → List Stage
  | [] => []
  | i :: ks => collectStage d i ks cs :: shift (group d cs i) (collect d cs ks)

theorem collect_sweep (ord : ks.Pairwise (· < ·)) :
    Sweep (rows d cs ks) (collect d cs ks) (groups d cs ks) := by
  induction ks with
  | nil => rw [rows_empty];exact .nil _
  | cons i ks ih =>
    obtain ⟨lt,ord⟩ := List.pairwise_cons.mp ord
    exact (peel_sweep d i ks cs lt).append ((ih ord).before (group d cs i))

@[simp] theorem collect_length : (collect d cs ks).length = ks.length := by
  induction ks <;> simp_all [collect]

/-- Number of pairs of distinct positions in increasing order. -/
def pairs : ℕ → ℕ
  | 0 => 0
  | n+1 => pairs n + n

theorem pairs_twice (n : ℕ) : 2*pairs n = n*(n-1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [pairs,Nat.mul_add,ih,Nat.add_sub_cancel]
    cases n <;> simp
    ring

theorem peel_count : (peel d i ks cs).length = pairs cs.length * ks.length := by
  induction cs with
  | nil => simp [peel,pairs]
  | cons c cs ih =>
    simp only [peel,List.length_append,List.length_map,ih,cross_count,row_length,
      group_length,List.length_cons,pairs]
    ring

theorem collect_count :
    (moves (collect d cs ks)).length = pairs cs.length * pairs ks.length := by
  induction ks with
  | nil => simp [collect,moves,pairs]
  | cons i ks ih =>
    rw [collect,show ∀ a l, moves (a :: l) = a.moves ++ moves l from fun _ _ => rfl,
      moves_shift,List.length_append,List.length_map,ih,List.length_cons,pairs]
    change (peel d i ks cs).length + _ = _
    rw [peel_count]
    ring

end Fourier.Secondary
