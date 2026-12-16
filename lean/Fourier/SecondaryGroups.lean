import Fourier.SecondaryCollect

/-!
# Inter-panel stages on collected groups

All bands from each of the two participating groups keep their
orientation throughout a group exchange. The exact count includes
one slot for every inter-panel band pair, even if its length is zero.
-/

namespace Fourier.Secondary

variable (cs : List ℕ) (i j : ℕ) (ks ls : List ℕ)

/-- At equal indices the original first panel is horizontal. -/
def groupStage : Stage :=
  ⟨fun x => if i ≤ j then x.side else !x.side,
    cross (group false cs i) (group true cs j)⟩

theorem group_mixed : (groupStage cs i j).Mixed := by
  intro m hm
  obtain ⟨hx,hy⟩ := cross_mem (xs := group false cs i) (ys := group true cs j) hm
  obtain ⟨a,_,ha⟩ := List.mem_map.mp hx
  obtain ⟨b,_,hb⟩ := List.mem_map.mp hy
  rw [← ha,← hb]
  by_cases le : i ≤ j
  · left
    simp [groupStage,le,Earlier]
    exact le.lt_or_eq
  · right
    simp only [groupStage,if_neg le,Earlier]
    exact ⟨rfl,rfl,Or.inl (lt_of_not_ge le)⟩

def pass (cs : List ℕ) (i : ℕ) : List ℕ → List Stage
  | [] => []
  | j :: ls => groupStage cs i j :: shift (group true cs j) (pass cs i ls)

theorem pass_sweep :
    Sweep (group false cs i ++ groups true cs ls) (pass cs i ls)
      (groups true cs ls ++ group false cs i) := by
  induction ls with
  | nil => simp only [groups,List.flatMap_nil,List.append_nil,List.nil_append,pass];exact .nil _
  | cons j ls ih =>
    have t := Sweep.single (groupStage cs i j)
      (cross_trace (group false cs i) (group true cs j)) (group_mixed cs i j)
    have m := t.after (groups true cs ls)
    rw [List.append_assoc,List.append_assoc] at m
    simpa only [groups,pass,List.flatMap_cons,List.append_assoc,List.cons_append,List.nil_append]
      using m.append (ih.before (group true cs j))

def interchange (cs : List ℕ) : List ℕ → List ℕ → List Stage
  | [],_ => []
  | i :: ks,ls =>
      shift (group false cs i) (interchange cs ks ls) ++ pass cs i ls

theorem interchange_sweep :
    Sweep (groups false cs ks ++ groups true cs ls) (interchange cs ks ls)
      (groups true cs ls ++ groups false cs ks) := by
  induction ks with
  | nil => simp only [groups,List.flatMap_nil,List.append_nil,List.nil_append,interchange];exact .nil _
  | cons i ks ih =>
    have t := (pass_sweep cs i ls).after (groups false cs ks)
    rw [List.append_assoc,List.append_assoc] at t
    simpa only [interchange,groups,List.flatMap_cons,List.append_assoc] using
      (ih.before (group false cs i)).append t

@[simp] theorem pass_length : (pass cs i ls).length = ls.length := by
  induction ls <;> simp_all [pass]

@[simp] theorem interchange_length :
    (interchange cs ks ls).length = ks.length * ls.length := by
  induction ks <;> simp_all [interchange,Nat.succ_mul]

theorem pass_count : (moves (pass cs i ls)).length = ls.length * cs.length ^ 2 := by
  induction ls with
  | nil => simp [pass,moves]
  | cons j ls ih =>
    rw [pass,show ∀ a l, moves (a :: l) = a.moves ++ moves l from fun _ _ => rfl,
      moves_shift,List.length_append,List.length_map,ih,List.length_cons]
    simp only [groupStage,cross_count,group_length]
    ring

theorem interchange_count :
    (moves (interchange cs ks ls)).length = ks.length * ls.length * cs.length ^ 2 := by
  induction ks with
  | nil => simp [interchange,moves]
  | cons i ks ih =>
    rw [interchange,moves_append,moves_shift,List.length_append,List.length_map,
      ih,pass_count,List.length_cons]
    ring

end Fourier.Secondary
